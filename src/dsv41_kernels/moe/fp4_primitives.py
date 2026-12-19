# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Shared FP4 gate selection and activation quantization."""

import cannbotdsl as d
from cannbotdsl import (
    PIPE,
    Buffer,
    Constexpr,
    MemLoc,
    get_block_idx,
    get_ctrl,
    get_subblock_id,
    is_aiv,
    jit,
    mem_copy,
    scalar,
    set_ctrl,
)
from cannbotdsl import (
    dtypes as dt,
)
from cannbotdsl.lang import vf
from cannbotdsl.ops import reg
from cannbotdsl.ops.reg.cast import RoundingMode
from cannbotdsl.tensor import from_tensor, make_layout

from .._internal.sync_contract import FP4_GATE_LOGITS

H, LIVE_K, KP = 5120, 288, 320


@jit
def activate(src, q, sf, gain=None, multiplier=1.0, padded: Constexpr[int] = 0):
    # Five FP32 vectors, two MX groups each. The final group is masked to 0.
    with vf(mode="simd"):
        all32 = reg.full_mask()
        first, _ = reg.update_mask(32, elem_bits=32)
        zero = reg.vdups(dt.float32(0), dtype=dt.float32)
        index = reg.varange(dt.uint32(0), dt.uint32)
        high = reg.vadds(
            reg.vbitwise_and(index, reg.vdups(dt.uint32(31), dtype=dt.uint32), mask=all32), dt.uint32(32), mask=all32
        )
        if d.const_expr(gain is not None):
            weight = reg.vmuls(reg.vload_broadcast(gain, 0), multiplier, mask=all32)
        for j in d.range(5, unroll=5):
            g = reg.vcast(reg.vload_unpack(src, j * 64, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=all32)
            u = reg.vcast(
                reg.vload_unpack(src, LIVE_K + j * 64, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=all32
            )
            g = reg.vmins(g, dt.float32(10), mask=all32)
            u = reg.vmaxs(reg.vmins(u, dt.float32(10), mask=all32), dt.float32(-10), mask=all32)
            denom = reg.vadds(reg.vexp_sub(zero, g, mask=all32), dt.float32(1), mask=all32)
            if d.const_expr(padded == 2):
                # The unfused shared expert rounds sigmoid and gate * sigmoid to BF16.
                one = reg.vdups(dt.float32(1), dtype=dt.float32)
                sig = reg.vcast(reg.vdiv(one, denom, mask=all32), dt.bfloat16, mask=all32, rounding=RoundingMode.RN)
                silu = reg.vmul(g, reg.vcast(sig, dt.float32, mask=all32), mask=all32)
                silu = reg.vcast(silu, dt.bfloat16, mask=all32, rounding=RoundingMode.RN)
                val = reg.vmul(reg.vcast(silu, dt.float32, mask=all32), u, mask=all32)
            else:
                val = reg.vmul(reg.vdiv(g, denom, mask=all32), u, mask=all32)
            if d.const_expr(padded != 0):
                rounded = reg.vcast(val, dt.bfloat16, mask=all32, rounding=RoundingMode.RN)
                val = reg.vcast(rounded, dt.float32, mask=all32)
            if d.const_expr(gain is not None):
                val = reg.vmul(val, weight, mask=all32)
            live = reg.vlts(index, dt.uint32(LIVE_K - 64 * j), mask=all32)
            val = reg.vselect(val, zero, cond_mask=live)
            mag = reg.vreinterpret(reg.vabs(val, mask=all32), dt.uint32)
            lo_max = reg.vdup(reg.vreduce_max(mag, mask=first), mask=all32)
            hi_max = reg.vdup(reg.vreduce_max(reg.vgather_reg(mag, high), mask=first), mask=all32)
            # Padded draft uses MAX_EXPONENT. Target continues to use CEIL.
            peak = reg.vmaxs(reg.vselect(lo_max, hi_max, cond_mask=first), dt.uint32(0x38D1B717), mask=all32)
            if d.const_expr(padded == 0):
                peak = reg.vadds(peak, dt.uint32(0x1FFFFF), mask=all32)
            exp = reg.vshr(peak, 23, mask=all32)
            code = reg.vsub(exp, reg.vdups(dt.uint32(8), dtype=dt.uint32), mask=all32)
            inv = reg.vshl(reg.vsub(reg.vdups(dt.uint32(254), dtype=dt.uint32), code, mask=all32), 23, mask=all32)
            z = reg.vmul(val, reg.vreinterpret(inv, dt.float32), mask=all32)
            if d.const_expr(padded != 0):
                # MAX_EXPONENT can exceed the largest finite E4M3 value before casting.
                z = reg.vmaxs(reg.vmins(z, dt.float32(448), mask=all32), dt.float32(-448), mask=all32)
            y = reg.vcast(z, dt.float8_e4m3fn, mask=all32, saturate=True)
            reg.vstore_pack(q, j * 64, y, all32, pack_mode=reg.PackMode.B32_TO_B8)
            reg.vstore_first(sf, j * 2, reg.vreinterpret_lanes(code, dt.uint8))
            reg.vstore_first(sf, j * 2 + 1, reg.vreinterpret_lanes(reg.vgather_reg(code, high), dt.uint8))


@jit
def gate_topk(logits, text, visual, img, ids, prob, factor):
    row = dt.int64(get_block_idx()) * 2 + dt.int64(get_subblock_id())
    if is_aiv():
        saved = get_ctrl()
        set_ctrl(saved & ~((1 << 60) | (1 << 48)))
        xx = Buffer(MemLoc.UB, dt.float32, make_layout((3072,)))
        cb = Buffer(MemLoc.UB, dt.float32, make_layout((384,)))
        score = Buffer(MemLoc.UB, dt.float32, make_layout((384,)))
        rank = Buffer(MemLoc.UB, dt.float32, make_layout((384,)))
        tmp = Buffer(MemLoc.UB, dt.int32, make_layout((128,)))
        weights = Buffer(MemLoc.UB, dt.float32, make_layout((64,)))
        if row < 6:
            if scalar.load_bypass(img.ptr(row)) != 0:
                mem_copy(cb, visual)
            else:
                mem_copy(cb, text)
        # Read the token-specific bias before waiting on split-K products.
        wait = d.BlockSync("all_cube_to_vec", flag_id=FP4_GATE_LOGITS)
        wait.wait(PIPE.S)
        if row < 6:
            mem_copy(xx, logits[row : row + 1, None].reshape(3072))
            with vf(mode="simd"):
                m = reg.full_mask()
                take, _ = reg.update_mask(6, elem_bits=32)
                one = reg.vdups(dt.float32(1), dtype=dt.float32)
                # Use the same sqrtsoftplus approximation and tie order as mega_gate.
                for j in d.range(6, unroll=6):
                    z = reg.vload(xx, j * 64)
                    z = reg.vadd(z, reg.vload(xx, 384 + j * 64), mask=m)
                    z = reg.vadd(z, reg.vload(xx, 768 + j * 64), mask=m)
                    z = reg.vadd(z, reg.vload(xx, 1152 + j * 64), mask=m)
                    z = reg.vadd(z, reg.vload(xx, 1536 + j * 64), mask=m)
                    z = reg.vadd(z, reg.vload(xx, 1920 + j * 64), mask=m)
                    z = reg.vadd(z, reg.vload(xx, 2304 + j * 64), mask=m)
                    z = reg.vadd(z, reg.vload(xx, 2688 + j * 64), mask=m)
                    a = reg.vexp(reg.vmuls(reg.vabs(z, mask=m), dt.float32(-0.5), mask=m), mask=m)
                    t = reg.vsub(one, reg.vmul(a, a, mask=m), mask=m)
                    p = reg.vdups(dt.float32(0.000471802573883906), dtype=dt.float32)
                    p = reg.vmadd(p, t, reg.vdups(dt.float32(-0.0004226923920214176), dtype=dt.float32), mask=m)
                    p = reg.vmadd(p, t, reg.vdups(dt.float32(-8.536428504157811e-05), dtype=dt.float32), mask=m)
                    p = reg.vmadd(p, t, reg.vdups(dt.float32(0.002192076062783599), dtype=dt.float32), mask=m)
                    p = reg.vmadd(p, t, reg.vdups(dt.float32(0.000292900949716568), dtype=dt.float32), mask=m)
                    p = reg.vmadd(p, t, reg.vdups(dt.float32(0.004986039828509092), dtype=dt.float32), mask=m)
                    p = reg.vmadd(p, t, reg.vdups(dt.float32(0.011144610121846199), dtype=dt.float32), mask=m)
                    p = reg.vmadd(p, t, reg.vdups(dt.float32(0.03287079185247421), dtype=dt.float32), mask=m)
                    p = reg.vmadd(p, t, reg.vdups(dt.float32(0.11599518358707428), dtype=dt.float32), mask=m)
                    p = reg.vmadd(p, t, reg.vdups(dt.float32(0.8325546383857727), dtype=dt.float32), mask=m)
                    neg = reg.vmul(a, p, mask=m)
                    pos = reg.vsqrt(reg.vmula(reg.vmaxs(z, dt.float32(0), mask=m), neg, neg, mask=m), mask=m)
                    s = reg.vselect(pos, neg, cond_mask=reg.vgts(z, dt.float32(0), mask=m))
                    reg.vstore(score, j * 64, s, m)
                    reg.vstore(rank, j * 64, reg.vadd(s, reg.vload(cb, j * 64), mask=m), m)
                reg.vmem_bar()
                lanes = reg.varange(dt.int32(0), dt.int32)
                zero = reg.vdups(dt.int32(0), dtype=dt.int32)
                # Mask with the last valid index to keep NaN inputs in bounds.
                invalid = reg.vdups(dt.int32(383), dtype=dt.int32)
                exclude = reg.vdups(dt.float32(-3e38), dtype=dt.float32)
                ranks0 = reg.vload(rank, 0)
                ranks1 = reg.vload(rank, 64)
                ranks2 = reg.vload(rank, 128)
                ranks3 = reg.vload(rank, 192)
                ranks4 = reg.vload(rank, 256)
                ranks5 = reg.vload(rank, 320)
                ids0 = lanes
                ids1 = reg.vadds(lanes, dt.int32(64), mask=m)
                ids2 = reg.vadds(lanes, dt.int32(128), mask=m)
                ids3 = reg.vadds(lanes, dt.int32(192), mask=m)
                ids4 = reg.vadds(lanes, dt.int32(256), mask=m)
                ids5 = reg.vadds(lanes, dt.int32(320), mask=m)
                chosen = zero
                for k in d.range(6, unroll=6):
                    m01 = reg.vmax(ranks0, ranks1, mask=m)
                    m23 = reg.vmax(ranks2, ranks3, mask=m)
                    m45 = reg.vmax(ranks4, ranks5, mask=m)
                    peak = reg.vdup(reg.vreduce_max(reg.vmax(reg.vmax(m01, m23, mask=m), m45, mask=m), mask=m), mask=m)
                    p0 = reg.vselect(ids0, invalid, cond_mask=reg.veq(ranks0, peak, mask=m))
                    p1 = reg.vselect(ids1, invalid, cond_mask=reg.veq(ranks1, peak, mask=m))
                    p2 = reg.vselect(ids2, invalid, cond_mask=reg.veq(ranks2, peak, mask=m))
                    p3 = reg.vselect(ids3, invalid, cond_mask=reg.veq(ranks3, peak, mask=m))
                    p4 = reg.vselect(ids4, invalid, cond_mask=reg.veq(ranks4, peak, mask=m))
                    p5 = reg.vselect(ids5, invalid, cond_mask=reg.veq(ranks5, peak, mask=m))
                    p01 = reg.vmin(p0, p1, mask=m)
                    p23 = reg.vmin(p2, p3, mask=m)
                    p45 = reg.vmin(p4, p5, mask=m)
                    idx = reg.vdup(reg.vreduce_min(reg.vmin(reg.vmin(p01, p23, mask=m), p45, mask=m), mask=m), mask=m)
                    chosen = reg.vselect(idx, chosen, cond_mask=reg.veqs(lanes, dt.int32(k), mask=m))
                    ranks0 = reg.vselect(exclude, ranks0, cond_mask=reg.veq(ids0, idx, mask=m))
                    ranks1 = reg.vselect(exclude, ranks1, cond_mask=reg.veq(ids1, idx, mask=m))
                    ranks2 = reg.vselect(exclude, ranks2, cond_mask=reg.veq(ids2, idx, mask=m))
                    ranks3 = reg.vselect(exclude, ranks3, cond_mask=reg.veq(ids3, idx, mask=m))
                    ranks4 = reg.vselect(exclude, ranks4, cond_mask=reg.veq(ids4, idx, mask=m))
                    ranks5 = reg.vselect(exclude, ranks5, cond_mask=reg.veq(ids5, idx, mask=m))
                val = reg.vgather(score, reg.vreinterpret(chosen, dt.uint32), mask=take)
                denom = reg.vadds(reg.vdup(reg.vreduce_sum(val, mask=take), mask=m), dt.float32(1e-20), mask=m)
                gain = reg.vmuls(reg.vdiv(val, denom, mask=take), factor, mask=take)
                reg.vstore(weights, 0, gain, take)
                reg.vstore_interleave(tmp, 0, chosen, zero)
            mem_copy(prob[row * 6 : row * 6 + 6], weights[:6])
            mem_copy(ids[row * 6 : row * 6 + 6], from_tensor(tmp, dt.int64, make_layout((6,)), data_format="nd"))
        set_ctrl(saved)


@jit
def gate_topk_fast(logits, text, visual, img, ids, prob, factor):
    # 4-split reduction (1536 fp32 = 6 KB vs 12 KB) + tie-exact lane-wise (val, id) pair-merge Top-6.
    row = dt.int64(get_block_idx()) * 2 + dt.int64(get_subblock_id())
    if is_aiv():
        saved = get_ctrl()
        set_ctrl(saved & ~((1 << 60) | (1 << 48)))
        xx = Buffer(MemLoc.UB, dt.float32, make_layout((1536,)))
        cb = Buffer(MemLoc.UB, dt.float32, make_layout((384,)))
        score = Buffer(MemLoc.UB, dt.float32, make_layout((384,)))
        rank = Buffer(MemLoc.UB, dt.float32, make_layout((384,)))
        tmp = Buffer(MemLoc.UB, dt.int32, make_layout((128,)))
        weights = Buffer(MemLoc.UB, dt.float32, make_layout((64,)))
        if row < 6:
            if scalar.load_bypass(img.ptr(row)) != 0:
                mem_copy(cb, visual)
            else:
                mem_copy(cb, text)
        wait = d.BlockSync("all_cube_to_vec", flag_id=FP4_GATE_LOGITS)
        wait.wait(PIPE.S)
        if row < 6:
            mem_copy(xx, logits[row : row + 1, 0:1536].reshape(1536))
            with vf(mode="simd"):
                m = reg.full_mask()
                take, _ = reg.update_mask(6, elem_bits=32)
                one = reg.vdups(dt.float32(1), dtype=dt.float32)
                for j in d.range(6, unroll=6):
                    z0 = reg.vadd(reg.vload(xx, j * 64), reg.vload(xx, 384 + j * 64), mask=m)
                    z1 = reg.vadd(reg.vload(xx, 768 + j * 64), reg.vload(xx, 1152 + j * 64), mask=m)
                    z = reg.vadd(z0, z1, mask=m)
                    a = reg.vexp(reg.vmuls(reg.vabs(z, mask=m), dt.float32(-0.5), mask=m), mask=m)
                    t = reg.vsub(one, reg.vmul(a, a, mask=m), mask=m)
                    p = reg.vdups(dt.float32(0.000471802573883906), dtype=dt.float32)
                    p = reg.vmadd(p, t, reg.vdups(dt.float32(-0.0004226923920214176), dtype=dt.float32), mask=m)
                    p = reg.vmadd(p, t, reg.vdups(dt.float32(-8.536428504157811e-05), dtype=dt.float32), mask=m)
                    p = reg.vmadd(p, t, reg.vdups(dt.float32(0.002192076062783599), dtype=dt.float32), mask=m)
                    p = reg.vmadd(p, t, reg.vdups(dt.float32(0.000292900949716568), dtype=dt.float32), mask=m)
                    p = reg.vmadd(p, t, reg.vdups(dt.float32(0.004986039828509092), dtype=dt.float32), mask=m)
                    p = reg.vmadd(p, t, reg.vdups(dt.float32(0.011144610121846199), dtype=dt.float32), mask=m)
                    p = reg.vmadd(p, t, reg.vdups(dt.float32(0.03287079185247421), dtype=dt.float32), mask=m)
                    p = reg.vmadd(p, t, reg.vdups(dt.float32(0.11599518358707428), dtype=dt.float32), mask=m)
                    p = reg.vmadd(p, t, reg.vdups(dt.float32(0.8325546383857727), dtype=dt.float32), mask=m)
                    neg = reg.vmul(a, p, mask=m)
                    pos = reg.vsqrt(reg.vmula(reg.vmaxs(z, dt.float32(0), mask=m), neg, neg, mask=m), mask=m)
                    s = reg.vselect(pos, neg, cond_mask=reg.vgts(z, dt.float32(0), mask=m))
                    reg.vstore(score, j * 64, s, m)
                    reg.vstore(rank, j * 64, reg.vadd(s, reg.vload(cb, j * 64), mask=m), m)
                reg.vmem_bar()
                lanes = reg.varange(dt.int32(0), dt.int32)
                zero = reg.vdups(dt.int32(0), dtype=dt.int32)
                invalid = reg.vdups(dt.int32(383), dtype=dt.int32)
                exclude = reg.vdups(dt.float32(-3e38), dtype=dt.float32)
                ranks0 = reg.vload(rank, 0)
                ranks1 = reg.vload(rank, 64)
                ranks2 = reg.vload(rank, 128)
                ranks3 = reg.vload(rank, 192)
                ranks4 = reg.vload(rank, 256)
                ranks5 = reg.vload(rank, 320)
                ids0 = lanes
                ids1 = reg.vadds(lanes, dt.int32(64), mask=m)
                ids2 = reg.vadds(lanes, dt.int32(128), mask=m)
                ids3 = reg.vadds(lanes, dt.int32(192), mask=m)
                ids4 = reg.vadds(lanes, dt.int32(256), mask=m)
                ids5 = reg.vadds(lanes, dt.int32(320), mask=m)
                chosen = zero
                for k in d.range(6, unroll=6):
                    # Lane-wise (val, id) pair merge: vge keeps strictly smaller expert ID on ties.
                    c01 = reg.vge(ranks0, ranks1, mask=m)
                    m01 = reg.vselect(ranks0, ranks1, cond_mask=c01)
                    i01 = reg.vselect(ids0, ids1, cond_mask=c01)
                    c23 = reg.vge(ranks2, ranks3, mask=m)
                    m23 = reg.vselect(ranks2, ranks3, cond_mask=c23)
                    i23 = reg.vselect(ids2, ids3, cond_mask=c23)
                    c45 = reg.vge(ranks4, ranks5, mask=m)
                    m45 = reg.vselect(ranks4, ranks5, cond_mask=c45)
                    i45 = reg.vselect(ids4, ids5, cond_mask=c45)
                    c0123 = reg.vge(m01, m23, mask=m)
                    m0123 = reg.vselect(m01, m23, cond_mask=c0123)
                    i0123 = reg.vselect(i01, i23, cond_mask=c0123)
                    call = reg.vge(m0123, m45, mask=m)
                    best_val = reg.vselect(m0123, m45, cond_mask=call)
                    best_id = reg.vselect(i0123, i45, cond_mask=call)
                    peak = reg.vdup(reg.vreduce_max(best_val, mask=m), mask=m)
                    cand = reg.vselect(best_id, invalid, cond_mask=reg.veq(best_val, peak, mask=m))
                    idx = reg.vdup(reg.vreduce_min(cand, mask=m), mask=m)
                    chosen = reg.vselect(idx, chosen, cond_mask=reg.veqs(lanes, dt.int32(k), mask=m))
                    ranks0 = reg.vselect(exclude, ranks0, cond_mask=reg.veq(ids0, idx, mask=m))
                    ranks1 = reg.vselect(exclude, ranks1, cond_mask=reg.veq(ids1, idx, mask=m))
                    ranks2 = reg.vselect(exclude, ranks2, cond_mask=reg.veq(ids2, idx, mask=m))
                    ranks3 = reg.vselect(exclude, ranks3, cond_mask=reg.veq(ids3, idx, mask=m))
                    ranks4 = reg.vselect(exclude, ranks4, cond_mask=reg.veq(ids4, idx, mask=m))
                    ranks5 = reg.vselect(exclude, ranks5, cond_mask=reg.veq(ids5, idx, mask=m))
                val = reg.vgather(score, reg.vreinterpret(chosen, dt.uint32), mask=take)
                denom = reg.vadds(reg.vdup(reg.vreduce_sum(val, mask=take), mask=m), dt.float32(1e-20), mask=m)
                gain = reg.vmuls(reg.vdiv(val, denom, mask=take), factor, mask=take)
                reg.vstore(weights, 0, gain, take)
                reg.vstore_interleave(tmp, 0, chosen, zero)
            mem_copy(prob[row * 6 : row * 6 + 6], weights[:6])
            mem_copy(ids[row * 6 : row * 6 + 6], from_tensor(tmp, dt.int64, make_layout((6,)), data_format="nd"))
        set_ctrl(saved)
