# SPDX-License-Identifier: Apache-2.0
"""R22.6 (W4B v4.6): Native FP4xFP4 MX Cube MoE + Fixed-Offset Nested Slicing +
Adaptive Sigma(S_t)<=16 + 2-Wave UP->SwiGLU(lane==1)->Preloaded-DOWN (06a/06b/06c)."""

from functools import cache
from typing import TYPE_CHECKING

from .._internal import sync_contract
from .._internal.core_grid import TRACK_F_GRID, TRACK_OWNERS, CoreGrid
from ..comm import config as ubmem
from .config import FP4MoEConfig

if TYPE_CHECKING:
    from ..fused_layer.spec import FusedLayerSpec

_DEFAULT_CONFIG = FP4MoEConfig()

H, LIVE_K, KP, N_UP = 5120, 288, 320, 576
UP_TILE, UP_CHUNK, UP_STEP = 96, 1280, 640
DN_BIG, DN_SUB = 320, 160
DN_TILE_BYTES = DN_BIG * KP // 2  # 51,200 B (5 x 320 x 32 B 1D NZ, single DMA)
TARGET_EXPERTS, TARGET_TOKENS, TARGET_TOPK, TARGET_ROUTES = 384, 6, 6, 36
DSPARK_EXPERTS, DSPARK_TOKENS, DSPARK_TOPK, DSPARK_ROUTES = 128, 5, 3, 15
DEDUP_META_I32 = 128  # [0]=num_u, [1..36]=desc, [40..75]=orig, [80..115]=(u<<3)|tok


@cache
def build_fp4_moe_body(
    config: FP4MoEConfig,
    *,
    bf16_ep: bool = True,
    draft: bool = False,
    routed_only: bool = False,
    prefill: bool = False,
    grid: CoreGrid = TRACK_F_GRID,
):
    """Return the native expert body for fixed TP8 geometry."""
    resident_aic = grid.num_aic
    release_begin = grid.down_release_begin
    dedup_lane = grid.dedup_lane
    push_lanes = grid.w4b_push_lanes
    import cannbotdsl as d
    from cannbotdsl import (
        PIPE,
        Buffer,
        Constexpr,
        MemLoc,
        copy_options,
        cube_pipe_barrier,
        get_block_idx,
        get_ctrl,
        get_subblock_id,
        is_aic,
        is_aiv,
        jit,
        mem_copy,
        scalar,
        set_ctrl,
        vec_pipe_barrier,
    )
    from cannbotdsl import (
        dtypes as dt,
    )
    from cannbotdsl.lang import vf
    from cannbotdsl.ops import reg
    from cannbotdsl.ops.cube import enable_fp8, set_fp32_mode, set_mmad_direction
    from cannbotdsl.ops.matmul import matmul
    from cannbotdsl.ops.reg.cast import RegLayout, RoundingMode
    from cannbotdsl.ops.sync import (
        BlockSync,
        cube_sync_notify,
        cube_sync_wait,
        onchip_rewind,
    )
    from cannbotdsl.ring_buffer import RingBuffer
    from cannbotdsl.tensor import from_tensor, make_layout, make_pointer, make_tensor, tile_slice

    from .fp4_primitives import activate, gate_topk, gate_topk_fast

    CACHE_NOTALLOC_KEEP = 4
    DATA_OFFSET = ubmem.DATA_OFFSET
    EPOCH_OFFSET = ubmem.EPOCH_OFFSET
    NUM_SLOTS = ubmem.NUM_SLOTS
    PEER_TABLE_OFFSET = ubmem.PEER_TABLE_OFFSET
    SLOT_BYTES = ubmem.SLOT_BYTES
    WORLD_SIZE = ubmem.WORLD_SIZE
    S_VAL = config.slices
    pramp_mode = config.pramp_mode
    use_pramp_core = pramp_mode > 0
    use_dn_pramp = config.dn_pramp
    use_midu_bal = config.midu_bal
    use_early_al1 = (pramp_mode == 1) and (not draft)
    use_tsplit = config.tsplit and S_VAL != 2
    t_dim = DSPARK_TOKENS if draft else TARGET_TOKENS
    routes_n = DSPARK_ROUTES if draft else TARGET_ROUTES

    @jit
    def _build_fp4_dedup_meta(ids, prob, meta_gm, target_aiv: Constexpr[int] = 0):
        if is_aiv():
            aiv_m = dt.int64(get_block_idx()) * 2 + dt.int64(get_subblock_id())
            if aiv_m == target_aiv:
                raw = Buffer(MemLoc.UB, dt.int64, make_layout((64,)))
                pr_ub = Buffer(MemLoc.UB, dt.float32, make_layout((64,)))
                keys = Buffer(MemLoc.UB, dt.int32, make_layout((64,)))
                ordered = Buffer(MemLoc.UB, dt.int32, make_layout((64,)))
                meta = Buffer(MemLoc.UB, dt.int32, make_layout((DEDUP_META_I32,)))
                mem_copy(raw[:routes_n], ids[:routes_n], options=copy_options(pad_val=0))
                mem_copy(pr_ub[:routes_n], prob[:routes_n], options=copy_options(pad_val=0))
                words = from_tensor(raw, dt.int32, make_layout((128,)))
                vec_pipe_barrier(PIPE.ALL)
                with vf(mode="simd"):
                    m = reg.full_mask()
                    lanes = reg.varange(dt.int32(0), dt.int32)
                    zero = reg.vdups(dt.int32(0), dtype=dt.int32)
                    one = reg.vdups(dt.int32(1), dtype=dt.int32)
                    tail = reg.vdups(dt.int32(63), dtype=dt.int32)
                    c_ffff = reg.vdups(dt.int32(0xFFFF), dtype=dt.int32)
                    valid = reg.vlts(lanes, dt.int32(routes_n), mask=m)
                    exp, _ = reg.vload_deinterleave(words, 0)
                    pf = reg.vmaxs(reg.vload(pr_ub, 0), dt.float32(0.0), mask=m)
                    pu = reg.vreinterpret(pf, dt.uint32)
                    p16 = reg.vmin(reg.vreinterpret(reg.vshr(pu, 15, mask=m), dt.int32), c_ffff, mask=m)
                    inv_p16 = reg.vsub(c_ffff, p16, mask=m)
                    key = reg.vbitwise_or(
                        reg.vbitwise_or(reg.vshl(exp, 22, mask=m), reg.vshl(inv_p16, 6, mask=m), mask=m),
                        lanes,
                        mask=m,
                    )
                    reg.vstore(keys, 0, key, m)
                    reg.vstore(meta, 0, zero, m)
                    reg.vstore(meta, 64, zero, m)
                    reg.vmem_bar(mode="vst_vld")
                    rank = zero
                    for i in d.range(routes_n, unroll=5 if draft else 6):
                        peer = reg.vload_broadcast(keys, i)
                        smaller = reg.vgt(key, peer, mask=m)
                        rank = reg.vadd(rank, reg.vselect(one, zero, cond_mask=smaller), mask=m)
                    reg.vscatter(ordered, key, reg.vreinterpret(rank, dt.uint32), mask=valid)
                    reg.vmem_bar(mode="vst_vld")
                    sorted_key = reg.vselect(
                        reg.vload(ordered, 0), reg.vdups(dt.int32(0x7FFFFFFF), dtype=dt.int32), cond_mask=valid
                    )
                    e = reg.vshr(sorted_key, 22, mask=m)
                    orig = reg.vbitwise_and(sorted_key, tail, mask=m)
                    prev = reg.vbitwise_and(reg.vadds(lanes, dt.int32(63), mask=m), tail, mask=m)
                    first = reg.vne(e, reg.vgather_reg(e, reg.vreinterpret(prev, dt.uint32)), mask=valid)
                    prefix = reg.vselect(one, zero, cond_mask=first)
                    for j in d.range(6, unroll=6):
                        step = 1 << j
                        pred = reg.vges(lanes, dt.int32(step), mask=m)
                        back = reg.vbitwise_and(reg.vadds(lanes, dt.int32(64 - step), mask=m), tail, mask=m)
                        addend = reg.vgather_reg(prefix, reg.vreinterpret(back, dt.uint32))
                        prefix = reg.vadd(prefix, reg.vselect(addend, zero, cond_mask=pred), mask=m)
                    u = reg.vsub(prefix, one, mask=m)
                    reg.vstore_first(meta, 0, reg.vreduce_max(prefix, mask=valid))
                    tok = reg.vshr(
                        reg.vmul(orig, reg.vdups(dt.int32(86 if draft else 43), dtype=dt.int32), mask=m), 8, mask=m
                    )
                    bit = reg.vselect(one, zero, cond_mask=reg.veq(tok, zero, mask=m))
                    for tk_b in d.range_constexpr(1, t_dim):
                        bit = reg.vselect(
                            reg.vdups(dt.int32(1 << tk_b), dtype=dt.int32),
                            bit,
                            cond_mask=reg.veq(tok, reg.vdups(dt.int32(tk_b), dtype=dt.int32), mask=m),
                        )
                    tmask = reg.vselect(bit, zero, cond_mask=valid)
                    cnt = reg.vselect(one, zero, cond_mask=valid)
                    for j in d.range(3, unroll=3):
                        step = 1 << j
                        nxt = reg.vbitwise_and(reg.vadds(lanes, dt.int32(step), mask=m), tail, mask=m)
                        same = reg.veq(e, reg.vgather_reg(e, reg.vreinterpret(nxt, dt.uint32)), mask=valid)
                        tmask = reg.vbitwise_or(
                            tmask,
                            reg.vselect(reg.vgather_reg(tmask, reg.vreinterpret(nxt, dt.uint32)), zero, cond_mask=same),
                            mask=m,
                        )
                        cnt = reg.vadd(
                            cnt,
                            reg.vselect(reg.vgather_reg(cnt, reg.vreinterpret(nxt, dt.uint32)), zero, cond_mask=same),
                            mask=m,
                        )
                    desc = reg.vbitwise_or(
                        reg.vbitwise_or(e, reg.vshl(tmask, 10, mask=m), mask=m),
                        reg.vbitwise_or(reg.vshl(lanes, 16, mask=m), reg.vshl(cnt, 22, mask=m), mask=m),
                        mask=m,
                    )
                    u_pos = reg.vadd(u, one, mask=m)
                    reg.vscatter(meta, desc, reg.vreinterpret(u_pos, dt.uint32), mask=first)
                    orig_pos = reg.vadds(lanes, dt.int32(40), mask=m)
                    reg.vscatter(meta, orig, reg.vreinterpret(orig_pos, dt.uint32), mask=valid)
                    u_tok = reg.vbitwise_or(reg.vshl(u, 3, mask=m), tok, mask=m)
                    ut_pos = reg.vadds(lanes, dt.int32(80), mask=m)
                    reg.vscatter(meta, u_tok, reg.vreinterpret(ut_pos, dt.uint32), mask=valid)
                    reg.vmem_bar(mode="vst_vld")
                vec_pipe_barrier(PIPE.ALL)
                mem_copy(meta_gm[:DEDUP_META_I32], meta[:DEDUP_META_I32])

    @jit
    def _decomp_128_fixed(
        r0,
        r1,
        bf_tmp,
        q_tmp,
        q_u32,
        q_out_flat,
        sf_out_flat,
        q_off: Constexpr[int],
        sf_off: Constexpr[int],
        n_slices: Constexpr[int],
    ):
        m32 = reg.full_mask()
        m16 = reg.full_mask(elem_bits=16)
        m8 = reg.full_mask(elem_bits=8)
        vl32 = reg.create_mask("vl32", elem_bits=32)
        iot = reg.varange(dt.uint32(0), dt.uint32)
        hi_idx = reg.vadds(
            reg.vbitwise_and(iot, reg.vdups(dt.uint32(31), dtype=dt.uint32), mask=m32), dt.uint32(32), mask=m32
        )
        z0_u = reg.vdups(dt.uint32(0), dtype=dt.uint32)
        c_bit = reg.vdups(dt.uint32(0x003FFFFF), dtype=dt.uint32)
        c_2 = reg.vdups(dt.uint32(2), dtype=dt.uint32)
        c_3 = reg.vdups(dt.uint32(3), dtype=dt.uint32)
        c_254 = reg.vdups(dt.uint32(254), dtype=dt.uint32)
        c_253 = reg.vdups(dt.uint32(253), dtype=dt.uint32)
        tiny = reg.vdups(dt.float32(1.0e-30), dtype=dt.float32)

        a0 = reg.vabs(r0, mask=m32)
        a1 = reg.vabs(r1, mask=m32)
        m0_lo = reg.vgather_reg(reg.vreduce_max(a0, mask=vl32), z0_u)
        m0_hi = reg.vgather_reg(reg.vreduce_max(reg.vgather_reg(a0, hi_idx), mask=vl32), z0_u)
        m1_lo = reg.vgather_reg(reg.vreduce_max(a1, mask=vl32), z0_u)
        m1_hi = reg.vgather_reg(reg.vreduce_max(reg.vgather_reg(a1, hi_idx), mask=vl32), z0_u)
        mx0 = reg.vselect(m0_lo, m0_hi, cond_mask=vl32)
        mx1 = reg.vselect(m1_lo, m1_hi, cond_mask=vl32)
        u0 = reg.vreinterpret(reg.vmax(mx0, tiny, mask=m32), dt.uint32)
        u1 = reg.vreinterpret(reg.vmax(mx1, tiny, mask=m32), dt.uint32)
        e0 = reg.vmin(reg.vsub(reg.vshr(reg.vadd(u0, c_bit, mask=m32), 23, mask=m32), c_2, mask=m32), c_253, mask=m32)
        e1 = reg.vmin(reg.vsub(reg.vshr(reg.vadd(u1, c_bit, mask=m32), 23, mask=m32), c_2, mask=m32), c_253, mask=m32)
        inv0 = reg.vreinterpret(reg.vshl(reg.vsub(c_254, e0, mask=m32), 23, mask=m32), dt.float32)
        inv1 = reg.vreinterpret(reg.vshl(reg.vsub(c_254, e1, mask=m32), 23, mask=m32), dt.float32)
        n0 = reg.vmul(r0, inv0, mask=m32)
        n1 = reg.vmul(r1, inv1, mask=m32)

        for s in d.range_constexpr(n_slices):
            z0_bf = reg.vcast(n0, dt.bfloat16, mask=m32, rounding=RoundingMode.RN)
            z1_bf = reg.vcast(n1, dt.bfloat16, mask=m32, rounding=RoundingMode.RN)
            reg.vstore_pack(bf_tmp, 0, z0_bf, m32, pack_mode=reg.PackMode.B32_TO_B16)
            reg.vstore_pack(bf_tmp, 64, z1_bf, m32, pack_mode=reg.PackMode.B32_TO_B16)
            reg.vmem_bar(mode="vst_vld")
            q_fp4 = reg.vcast(
                reg.vload(bf_tmp, 0), dt.fp4x2_e2m1, mask=m16, rounding=RoundingMode.RN, reg_layout=RegLayout.ZERO
            )
            reg.vstore(q_tmp, 0, q_fp4, m8)
            reg.vmem_bar(mode="vst_vld")
            reg.vstore_pack(q_out_flat, s * q_off, reg.vload(q_u32, 0), m32, pack_mode=reg.PackMode.B32_TO_B8)
            reg.vstore_first(sf_out_flat, s * sf_off + 0, reg.vreinterpret_lanes(e0, dt.uint8))
            reg.vstore_first(sf_out_flat, s * sf_off + 1, reg.vreinterpret_lanes(reg.vgather_reg(e0, hi_idx), dt.uint8))
            reg.vstore_first(sf_out_flat, s * sf_off + 2, reg.vreinterpret_lanes(e1, dt.uint8))
            reg.vstore_first(sf_out_flat, s * sf_off + 3, reg.vreinterpret_lanes(reg.vgather_reg(e1, hi_idx), dt.uint8))
            if d.const_expr(s < n_slices - 1):
                dq128 = reg.vcast(q_fp4, dt.bfloat16, mask=m8, reg_layout=RegLayout.ZERO)
                reg.vstore(bf_tmp, 0, dq128, m16)
                reg.vmem_bar(mode="vst_vld")
                dq0 = reg.vcast(
                    reg.vload_unpack(bf_tmp, 0, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=m32
                )
                dq1 = reg.vcast(
                    reg.vload_unpack(bf_tmp, 64, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=m32
                )
                if d.const_expr(n_slices == 2 or s >= 1):
                    n0 = reg.vmuls(reg.vsub(n0, dq0, mask=m32), dt.float32(8.0), mask=m32)
                    n1 = reg.vmuls(reg.vsub(n1, dq1, mask=m32), dt.float32(8.0), mask=m32)
                    e0 = reg.vsub(e0, c_3, mask=m32)
                    e1 = reg.vsub(e1, c_3, mask=m32)
                else:
                    n0 = reg.vmuls(reg.vsub(n0, dq0, mask=m32), dt.float32(4.0), mask=m32)
                    n1 = reg.vmuls(reg.vsub(n1, dq1, mask=m32), dt.float32(4.0), mask=m32)
                    e0 = reg.vsub(e0, c_2, mask=m32)
                    e1 = reg.vsub(e1, c_2, mask=m32)

    @jit
    def _init_e_fixed(v):
        m32 = reg.full_mask()
        vl32 = reg.create_mask("vl32", elem_bits=32)
        iot = reg.varange(dt.uint32(0), dt.uint32)
        hi_idx = reg.vadds(
            reg.vbitwise_and(iot, reg.vdups(dt.uint32(31), dtype=dt.uint32), mask=m32), dt.uint32(32), mask=m32
        )
        z0_u = reg.vdups(dt.uint32(0), dtype=dt.uint32)
        c_bit = reg.vdups(dt.uint32(0x003FFFFF), dtype=dt.uint32)
        c_2 = reg.vdups(dt.uint32(2), dtype=dt.uint32)
        c_254 = reg.vdups(dt.uint32(254), dtype=dt.uint32)
        c_253 = reg.vdups(dt.uint32(253), dtype=dt.uint32)
        tiny = reg.vdups(dt.float32(1.0e-30), dtype=dt.float32)
        av = reg.vabs(v, mask=m32)
        ml = reg.vgather_reg(reg.vreduce_max(av, mask=vl32), z0_u)
        mh = reg.vgather_reg(reg.vreduce_max(reg.vgather_reg(av, hi_idx), mask=vl32), z0_u)
        mx = reg.vselect(ml, mh, cond_mask=vl32)
        uv = reg.vreinterpret(reg.vmax(mx, tiny, mask=m32), dt.uint32)
        ev = reg.vmin(reg.vsub(reg.vshr(reg.vadd(uv, c_bit, mask=m32), 23, mask=m32), c_2, mask=m32), c_253, mask=m32)
        inv = reg.vreinterpret(reg.vshl(reg.vsub(c_254, ev, mask=m32), 23, mask=m32), dt.float32)
        return ev, reg.vmul(v, inv, mask=m32)

    @jit
    def _eval_swiglu_vec(j_idx: Constexpr[int], src_f_v, weight_v, zero_v, first_m, m32_v):
        go = j_idx * 64
        uo = LIVE_K + j_idx * 64
        g = reg.vadd(
            reg.vcast(reg.vload_unpack(src_f_v, go, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=m32_v),
            reg.vcast(
                reg.vload_unpack(src_f_v, N_UP + go, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=m32_v
            ),
            mask=m32_v,
        )
        u = reg.vadd(
            reg.vcast(reg.vload_unpack(src_f_v, uo, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=m32_v),
            reg.vcast(
                reg.vload_unpack(src_f_v, N_UP + uo, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=m32_v
            ),
            mask=m32_v,
        )
        if d.const_expr(S_VAL >= 3):
            g = reg.vadd(
                g,
                reg.vcast(
                    reg.vload_unpack(src_f_v, 2 * N_UP + go, unpack_mode=reg.UnpackMode.B16_TO_B32),
                    dt.float32,
                    mask=m32_v,
                ),
                mask=m32_v,
            )
            u = reg.vadd(
                u,
                reg.vcast(
                    reg.vload_unpack(src_f_v, 2 * N_UP + uo, unpack_mode=reg.UnpackMode.B16_TO_B32),
                    dt.float32,
                    mask=m32_v,
                ),
                mask=m32_v,
            )
        if d.const_expr(S_VAL == 4):
            g = reg.vadd(
                g,
                reg.vcast(
                    reg.vload_unpack(src_f_v, 3 * N_UP + go, unpack_mode=reg.UnpackMode.B16_TO_B32),
                    dt.float32,
                    mask=m32_v,
                ),
                mask=m32_v,
            )
            u = reg.vadd(
                u,
                reg.vcast(
                    reg.vload_unpack(src_f_v, 3 * N_UP + uo, unpack_mode=reg.UnpackMode.B16_TO_B32),
                    dt.float32,
                    mask=m32_v,
                ),
                mask=m32_v,
            )
        g = reg.vmins(g, dt.float32(10.0), mask=m32_v)
        u = reg.vmaxs(reg.vmins(u, dt.float32(10.0), mask=m32_v), dt.float32(-10.0), mask=m32_v)
        denom = reg.vadds(reg.vexp_sub(zero_v, g, mask=m32_v), dt.float32(1.0), mask=m32_v)
        val = reg.vmul(reg.vmul(reg.vdiv(g, denom, mask=m32_v), u, mask=m32_v), weight_v, mask=m32_v)
        if d.const_expr(j_idx == 4):
            val = reg.vselect(val, zero_v, cond_mask=first_m)
        return val

    @jit
    def _decomp_288_batched_fixed(
        n0, n1, n2, n3, n4, bf_tmp, q_tmp, q_u32, q_out_flat, sf_out_flat, n_slices: Constexpr[int]
    ):
        m32 = reg.full_mask()
        m16 = reg.full_mask(elem_bits=16)
        m8 = reg.full_mask(elem_bits=8)
        vl32 = reg.create_mask("vl32", elem_bits=32)
        iot = reg.varange(dt.uint32(0), dt.uint32)
        hi_idx = reg.vadds(
            reg.vbitwise_and(iot, reg.vdups(dt.uint32(31), dtype=dt.uint32), mask=m32), dt.uint32(32), mask=m32
        )
        z0_u = reg.vdups(dt.uint32(0), dtype=dt.uint32)
        c_bit = reg.vdups(dt.uint32(0x003FFFFF), dtype=dt.uint32)
        c_2 = reg.vdups(dt.uint32(2), dtype=dt.uint32)
        c_3 = reg.vdups(dt.uint32(3), dtype=dt.uint32)
        c_254 = reg.vdups(dt.uint32(254), dtype=dt.uint32)
        c_253 = reg.vdups(dt.uint32(253), dtype=dt.uint32)
        c_127 = reg.vdups(dt.uint32(127), dtype=dt.uint32)
        tiny = reg.vdups(dt.float32(1.0e-30), dtype=dt.float32)
        z_f32 = reg.vdups(dt.float32(0.0), dtype=dt.float32)

        e0, n0 = _init_e_fixed(n0)
        e1, n1 = _init_e_fixed(n1)
        e2, n2 = _init_e_fixed(n2)
        e3, n3 = _init_e_fixed(n3)
        av4 = reg.vabs(n4, mask=vl32)
        m4_lo = reg.vgather_reg(reg.vreduce_max(av4, mask=vl32), z0_u)
        u4 = reg.vreinterpret(reg.vmax(m4_lo, tiny, mask=m32), dt.uint32)
        e4 = reg.vmin(reg.vsub(reg.vshr(reg.vadd(u4, c_bit, mask=m32), 23, mask=m32), c_2, mask=m32), c_253, mask=m32)
        inv4 = reg.vreinterpret(reg.vshl(reg.vsub(c_254, e4, mask=m32), 23, mask=m32), dt.float32)
        n4 = reg.vselect(reg.vmul(n4, inv4, mask=m32), z_f32, cond_mask=vl32)

        for s in d.range_constexpr(n_slices):
            reg.vstore_pack(
                bf_tmp,
                0,
                reg.vcast(n0, dt.bfloat16, mask=m32, rounding=RoundingMode.RN),
                m32,
                pack_mode=reg.PackMode.B32_TO_B16,
            )
            reg.vstore_pack(
                bf_tmp,
                64,
                reg.vcast(n1, dt.bfloat16, mask=m32, rounding=RoundingMode.RN),
                m32,
                pack_mode=reg.PackMode.B32_TO_B16,
            )
            reg.vstore_pack(
                bf_tmp,
                128,
                reg.vcast(n2, dt.bfloat16, mask=m32, rounding=RoundingMode.RN),
                m32,
                pack_mode=reg.PackMode.B32_TO_B16,
            )
            reg.vstore_pack(
                bf_tmp,
                192,
                reg.vcast(n3, dt.bfloat16, mask=m32, rounding=RoundingMode.RN),
                m32,
                pack_mode=reg.PackMode.B32_TO_B16,
            )
            reg.vstore_pack(
                bf_tmp,
                256,
                reg.vcast(n4, dt.bfloat16, mask=m32, rounding=RoundingMode.RN),
                m32,
                pack_mode=reg.PackMode.B32_TO_B16,
            )
            reg.vstore_pack(
                bf_tmp,
                320,
                reg.vcast(z_f32, dt.bfloat16, mask=m32, rounding=RoundingMode.RN),
                m32,
                pack_mode=reg.PackMode.B32_TO_B16,
            )
            reg.vmem_bar(mode="vst_vld")

            q_a = reg.vcast(
                reg.vload(bf_tmp, 0), dt.fp4x2_e2m1, mask=m16, rounding=RoundingMode.RN, reg_layout=RegLayout.ZERO
            )
            reg.vstore(q_tmp, 0, q_a, m8)
            reg.vmem_bar(mode="vst_vld")
            reg.vstore_pack(q_out_flat, s * 192 + 0, reg.vload(q_u32, 0), m32, pack_mode=reg.PackMode.B32_TO_B8)

            q_b = reg.vcast(
                reg.vload(bf_tmp, 128), dt.fp4x2_e2m1, mask=m16, rounding=RoundingMode.RN, reg_layout=RegLayout.ZERO
            )
            reg.vstore(q_tmp, 0, q_b, m8)
            reg.vmem_bar(mode="vst_vld")
            reg.vstore_pack(q_out_flat, s * 192 + 64, reg.vload(q_u32, 0), m32, pack_mode=reg.PackMode.B32_TO_B8)

            q_c = reg.vcast(
                reg.vload(bf_tmp, 256), dt.fp4x2_e2m1, mask=m16, rounding=RoundingMode.RN, reg_layout=RegLayout.ZERO
            )
            reg.vstore(q_tmp, 0, q_c, m8)
            reg.vmem_bar(mode="vst_vld")
            reg.vstore_pack(q_out_flat, s * 192 + 128, reg.vload(q_u32, 0), m32, pack_mode=reg.PackMode.B32_TO_B8)

            reg.vstore_first(sf_out_flat, s * 32 + 0, reg.vreinterpret_lanes(e0, dt.uint8))
            reg.vstore_first(sf_out_flat, s * 32 + 1, reg.vreinterpret_lanes(reg.vgather_reg(e0, hi_idx), dt.uint8))
            reg.vstore_first(sf_out_flat, s * 32 + 2, reg.vreinterpret_lanes(e1, dt.uint8))
            reg.vstore_first(sf_out_flat, s * 32 + 3, reg.vreinterpret_lanes(reg.vgather_reg(e1, hi_idx), dt.uint8))
            reg.vstore_first(sf_out_flat, s * 32 + 4, reg.vreinterpret_lanes(e2, dt.uint8))
            reg.vstore_first(sf_out_flat, s * 32 + 5, reg.vreinterpret_lanes(reg.vgather_reg(e2, hi_idx), dt.uint8))
            reg.vstore_first(sf_out_flat, s * 32 + 6, reg.vreinterpret_lanes(e3, dt.uint8))
            reg.vstore_first(sf_out_flat, s * 32 + 7, reg.vreinterpret_lanes(reg.vgather_reg(e3, hi_idx), dt.uint8))
            reg.vstore_first(sf_out_flat, s * 32 + 8, reg.vreinterpret_lanes(e4, dt.uint8))
            reg.vstore_first(sf_out_flat, s * 32 + 9, reg.vreinterpret_lanes(c_127, dt.uint8))

            if d.const_expr(s < n_slices - 1):
                reg.vstore(bf_tmp, 0, reg.vcast(q_a, dt.bfloat16, mask=m8, reg_layout=RegLayout.ZERO), m16)
                reg.vstore(bf_tmp, 128, reg.vcast(q_b, dt.bfloat16, mask=m8, reg_layout=RegLayout.ZERO), m16)
                reg.vstore(bf_tmp, 256, reg.vcast(q_c, dt.bfloat16, mask=m8, reg_layout=RegLayout.ZERO), m16)
                reg.vmem_bar(mode="vst_vld")
                dq0 = reg.vcast(
                    reg.vload_unpack(bf_tmp, 0, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=m32
                )
                dq1 = reg.vcast(
                    reg.vload_unpack(bf_tmp, 64, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=m32
                )
                dq2 = reg.vcast(
                    reg.vload_unpack(bf_tmp, 128, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=m32
                )
                dq3 = reg.vcast(
                    reg.vload_unpack(bf_tmp, 192, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=m32
                )
                dq4 = reg.vcast(
                    reg.vload_unpack(bf_tmp, 256, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=m32
                )
                if d.const_expr(n_slices == 2 or s >= 1):
                    n0 = reg.vmuls(reg.vsub(n0, dq0, mask=m32), dt.float32(8.0), mask=m32)
                    n1 = reg.vmuls(reg.vsub(n1, dq1, mask=m32), dt.float32(8.0), mask=m32)
                    n2 = reg.vmuls(reg.vsub(n2, dq2, mask=m32), dt.float32(8.0), mask=m32)
                    n3 = reg.vmuls(reg.vsub(n3, dq3, mask=m32), dt.float32(8.0), mask=m32)
                    n4 = reg.vselect(
                        reg.vmuls(reg.vsub(n4, dq4, mask=m32), dt.float32(8.0), mask=m32), z_f32, cond_mask=vl32
                    )
                    e0 = reg.vsub(e0, c_3, mask=m32)
                    e1 = reg.vsub(e1, c_3, mask=m32)
                    e2 = reg.vsub(e2, c_3, mask=m32)
                    e3 = reg.vsub(e3, c_3, mask=m32)
                    e4 = reg.vsub(e4, c_3, mask=m32)
                else:
                    n0 = reg.vmuls(reg.vsub(n0, dq0, mask=m32), dt.float32(4.0), mask=m32)
                    n1 = reg.vmuls(reg.vsub(n1, dq1, mask=m32), dt.float32(4.0), mask=m32)
                    n2 = reg.vmuls(reg.vsub(n2, dq2, mask=m32), dt.float32(4.0), mask=m32)
                    n3 = reg.vmuls(reg.vsub(n3, dq3, mask=m32), dt.float32(4.0), mask=m32)
                    n4 = reg.vselect(
                        reg.vmuls(reg.vsub(n4, dq4, mask=m32), dt.float32(4.0), mask=m32), z_f32, cond_mask=vl32
                    )
                    e0 = reg.vsub(e0, c_2, mask=m32)
                    e1 = reg.vsub(e1, c_2, mask=m32)
                    e2 = reg.vsub(e2, c_2, mask=m32)
                    e3 = reg.vsub(e3, c_2, mask=m32)
                    e4 = reg.vsub(e4, c_2, mask=m32)

    @jit
    def decompose_x_bf(x_bf, x_fp4_gm, sx_fp4_gm, aiv_base: Constexpr[int] = 0, stripe=None):
        # 30-AIV single-vf 1024-BF16 decomposition (1 fused vf instead of 8 -> -0.82 us/L, 100% L0 bit-exact!)
        aiv_raw = dt.int64(get_block_idx()) * 2 + dt.int64(get_subblock_id())
        if d.const_expr(prefill):
            aiv_raw = stripe
        if aiv_raw >= aiv_base and aiv_raw < aiv_base + t_dim * 5:
            aiv = aiv_raw - aiv_base
            tok = aiv // 5
            c1024 = aiv % 5
            x_ub = Buffer(MemLoc.UB, dt.bfloat16, make_layout((1024,)))
            bf_tmp = Buffer(MemLoc.UB, dt.bfloat16, make_layout((128,)))
            q_tmp = Buffer(MemLoc.UB, dt.fp4x2_e2m1, make_layout((512,)))
            q_u32 = from_tensor(q_tmp, dt.uint32, make_layout((64,)))
            q_out = Buffer(MemLoc.UB, dt.uint8, make_layout((S_VAL, 512)))
            sf_out = Buffer(MemLoc.UB, dt.uint8, make_layout((S_VAL, 32)))
            q_flat = q_out.reshape(S_VAL * 512)
            sf_flat = sf_out.reshape(S_VAL * 32)
            mem_copy(x_ub, from_tensor(x_bf, dt.bfloat16, make_layout((1024,)), offset=(tok * H + c1024 * 1024) * 2))
            vec_pipe_barrier(PIPE.ALL)
            with vf(mode="simd"):
                m32 = reg.full_mask()
                m16 = reg.full_mask(elem_bits=16)
                m8 = reg.full_mask(elem_bits=8)
                vl32 = reg.create_mask("vl32", elem_bits=32)
                iot = reg.varange(dt.uint32(0), dt.uint32)
                hi_idx = reg.vadds(
                    reg.vbitwise_and(iot, reg.vdups(dt.uint32(31), dtype=dt.uint32), mask=m32), dt.uint32(32), mask=m32
                )
                z0_u = reg.vdups(dt.uint32(0), dtype=dt.uint32)
                c_bit = reg.vdups(dt.uint32(0x003FFFFF), dtype=dt.uint32)
                c_2 = reg.vdups(dt.uint32(2), dtype=dt.uint32)
                c_3 = reg.vdups(dt.uint32(3), dtype=dt.uint32)
                c_254 = reg.vdups(dt.uint32(254), dtype=dt.uint32)
                c_253 = reg.vdups(dt.uint32(253), dtype=dt.uint32)
                tiny = reg.vdups(dt.float32(1.0e-30), dtype=dt.float32)
                for chk in d.range(8):
                    r0 = reg.vcast(
                        reg.vload_unpack(x_ub, chk * 128, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=m32
                    )
                    r1 = reg.vcast(
                        reg.vload_unpack(x_ub, chk * 128 + 64, unpack_mode=reg.UnpackMode.B16_TO_B32),
                        dt.float32,
                        mask=m32,
                    )
                    a0 = reg.vabs(r0, mask=m32)
                    a1 = reg.vabs(r1, mask=m32)
                    m0_lo = reg.vgather_reg(reg.vreduce_max(a0, mask=vl32), z0_u)
                    m0_hi = reg.vgather_reg(reg.vreduce_max(reg.vgather_reg(a0, hi_idx), mask=vl32), z0_u)
                    m1_lo = reg.vgather_reg(reg.vreduce_max(a1, mask=vl32), z0_u)
                    m1_hi = reg.vgather_reg(reg.vreduce_max(reg.vgather_reg(a1, hi_idx), mask=vl32), z0_u)
                    mx0 = reg.vselect(m0_lo, m0_hi, cond_mask=vl32)
                    mx1 = reg.vselect(m1_lo, m1_hi, cond_mask=vl32)
                    u0 = reg.vreinterpret(reg.vmax(mx0, tiny, mask=m32), dt.uint32)
                    u1 = reg.vreinterpret(reg.vmax(mx1, tiny, mask=m32), dt.uint32)
                    e0 = reg.vmin(
                        reg.vsub(reg.vshr(reg.vadd(u0, c_bit, mask=m32), 23, mask=m32), c_2, mask=m32), c_253, mask=m32
                    )
                    e1 = reg.vmin(
                        reg.vsub(reg.vshr(reg.vadd(u1, c_bit, mask=m32), 23, mask=m32), c_2, mask=m32), c_253, mask=m32
                    )
                    inv0 = reg.vreinterpret(reg.vshl(reg.vsub(c_254, e0, mask=m32), 23, mask=m32), dt.float32)
                    inv1 = reg.vreinterpret(reg.vshl(reg.vsub(c_254, e1, mask=m32), 23, mask=m32), dt.float32)
                    n0 = reg.vmul(r0, inv0, mask=m32)
                    n1 = reg.vmul(r1, inv1, mask=m32)
                    for s in d.range_constexpr(S_VAL):
                        z0_bf = reg.vcast(n0, dt.bfloat16, mask=m32, rounding=RoundingMode.RN)
                        z1_bf = reg.vcast(n1, dt.bfloat16, mask=m32, rounding=RoundingMode.RN)
                        reg.vstore_pack(bf_tmp, 0, z0_bf, m32, pack_mode=reg.PackMode.B32_TO_B16)
                        reg.vstore_pack(bf_tmp, 64, z1_bf, m32, pack_mode=reg.PackMode.B32_TO_B16)
                        reg.vmem_bar(mode="vst_vld")
                        q_fp4 = reg.vcast(
                            reg.vload(bf_tmp, 0),
                            dt.fp4x2_e2m1,
                            mask=m16,
                            rounding=RoundingMode.RN,
                            reg_layout=RegLayout.ZERO,
                        )
                        reg.vstore(q_tmp, 0, q_fp4, m8)
                        reg.vmem_bar(mode="vst_vld")
                        reg.vstore_pack(
                            q_flat, s * 512 + chk * 64, reg.vload(q_u32, 0), m32, pack_mode=reg.PackMode.B32_TO_B8
                        )
                        reg.vstore_first(sf_flat, s * 32 + chk * 4 + 0, reg.vreinterpret_lanes(e0, dt.uint8))
                        reg.vstore_first(
                            sf_flat, s * 32 + chk * 4 + 1, reg.vreinterpret_lanes(reg.vgather_reg(e0, hi_idx), dt.uint8)
                        )
                        reg.vstore_first(sf_flat, s * 32 + chk * 4 + 2, reg.vreinterpret_lanes(e1, dt.uint8))
                        reg.vstore_first(
                            sf_flat, s * 32 + chk * 4 + 3, reg.vreinterpret_lanes(reg.vgather_reg(e1, hi_idx), dt.uint8)
                        )
                        if d.const_expr(s < S_VAL - 1):
                            dq128 = reg.vcast(q_fp4, dt.bfloat16, mask=m8, reg_layout=RegLayout.ZERO)
                            reg.vstore(bf_tmp, 0, dq128, m16)
                            reg.vmem_bar(mode="vst_vld")
                            dq0 = reg.vcast(
                                reg.vload_unpack(bf_tmp, 0, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=m32
                            )
                            dq1 = reg.vcast(
                                reg.vload_unpack(bf_tmp, 64, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                dt.float32,
                                mask=m32,
                            )
                            if d.const_expr(S_VAL == 2 or s >= 1):
                                n0 = reg.vmuls(reg.vsub(n0, dq0, mask=m32), dt.float32(8.0), mask=m32)
                                n1 = reg.vmuls(reg.vsub(n1, dq1, mask=m32), dt.float32(8.0), mask=m32)
                                e0 = reg.vsub(e0, c_3, mask=m32)
                                e1 = reg.vsub(e1, c_3, mask=m32)
                            else:
                                n0 = reg.vmuls(reg.vsub(n0, dq0, mask=m32), dt.float32(4.0), mask=m32)
                                n1 = reg.vmuls(reg.vsub(n1, dq1, mask=m32), dt.float32(4.0), mask=m32)
                                e0 = reg.vsub(e0, c_2, mask=m32)
                                e1 = reg.vsub(e1, c_2, mask=m32)
                reg.vmem_bar(mode="vst_vld")
            vec_pipe_barrier(PIPE.ALL)
            for s in d.range_constexpr(S_VAL):
                mem_copy(
                    from_tensor(
                        x_fp4_gm, dt.uint8, make_layout((512,)), offset=(tok * S_VAL + s) * (H // 2) + c1024 * 512
                    ),
                    from_tensor(q_out, dt.uint8, make_layout((512,)), offset=s * 512),
                )
                mem_copy(
                    from_tensor(
                        sx_fp4_gm, dt.uint8, make_layout((32,)), offset=(tok * S_VAL + s) * (H // 32) + c1024 * 32
                    ),
                    from_tensor(sf_out, dt.uint8, make_layout((32,)), offset=s * 32),
                )

    @jit
    def _quant_dense_floor_25(x_bf, x_mx8, sx_mx8, aiv_base: Constexpr[int] = 30):
        # Exact torch_npu.npu_dynamic_mx_quant(x, dst_type=float8_e4m3fn, scale_alg=0)
        # across 25 idle AIVs (5 tokens x 5 blocks of 1024 elements) during DSpark gate_mm.
        aiv = dt.int64(get_block_idx()) * 2 + dt.int64(get_subblock_id())
        if aiv >= aiv_base and aiv < aiv_base + t_dim * 5:
            idx = aiv - aiv_base
            tok = idx // 5
            blk = idx % 5
            x_ub = Buffer(MemLoc.UB, dt.bfloat16, make_layout((1024,)))
            q_ub = Buffer(MemLoc.UB, dt.float8_e4m3fn, make_layout((1024,)))
            sf_ub = Buffer(MemLoc.UB, dt.uint8, make_layout((32,)))
            mem_copy(x_ub, from_tensor(x_bf, dt.bfloat16, make_layout((1024,)), offset=(tok * H + blk * 1024) * 2))
            vec_pipe_barrier(PIPE.ALL)
            with vf(mode="simd"):
                m32 = reg.full_mask()
                vl32 = reg.create_mask("vl32", elem_bits=32)
                iot = reg.varange(dt.uint32(0), dt.uint32)
                hi_idx = reg.vadds(
                    reg.vbitwise_and(iot, reg.vdups(dt.uint32(31), dtype=dt.uint32), mask=m32), dt.uint32(32), mask=m32
                )
                z0_u = reg.vdups(dt.uint32(0), dtype=dt.uint32)
                c_8 = reg.vdups(dt.uint32(8), dtype=dt.uint32)
                c_254 = reg.vdups(dt.uint32(254), dtype=dt.uint32)
                c_tiny = reg.vdups(dt.uint32(0x00800000), dtype=dt.uint32)
                for chk in d.range(8):
                    r0 = reg.vcast(
                        reg.vload_unpack(x_ub, chk * 128, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=m32
                    )
                    r1 = reg.vcast(
                        reg.vload_unpack(x_ub, chk * 128 + 64, unpack_mode=reg.UnpackMode.B16_TO_B32),
                        dt.float32,
                        mask=m32,
                    )
                    a0 = reg.vreinterpret(reg.vabs(r0, mask=m32), dt.uint32)
                    a1 = reg.vreinterpret(reg.vabs(r1, mask=m32), dt.uint32)
                    m0_lo = reg.vgather_reg(reg.vreduce_max(a0, mask=vl32), z0_u)
                    m0_hi = reg.vgather_reg(reg.vreduce_max(reg.vgather_reg(a0, hi_idx), mask=vl32), z0_u)
                    m1_lo = reg.vgather_reg(reg.vreduce_max(a1, mask=vl32), z0_u)
                    m1_hi = reg.vgather_reg(reg.vreduce_max(reg.vgather_reg(a1, hi_idx), mask=vl32), z0_u)
                    p0 = reg.vmax(reg.vselect(m0_lo, m0_hi, cond_mask=vl32), c_tiny, mask=m32)
                    p1 = reg.vmax(reg.vselect(m1_lo, m1_hi, cond_mask=vl32), c_tiny, mask=m32)
                    er0 = reg.vshr(p0, 23, mask=m32)
                    er1 = reg.vshr(p1, 23, mask=m32)
                    c0 = reg.vmin(
                        reg.vselect(reg.vsub(er0, c_8, mask=m32), z0_u, cond_mask=reg.vge(er0, c_8, mask=m32)),
                        c_254,
                        mask=m32,
                    )
                    c1 = reg.vmin(
                        reg.vselect(reg.vsub(er1, c_8, mask=m32), z0_u, cond_mask=reg.vge(er1, c_8, mask=m32)),
                        c_254,
                        mask=m32,
                    )
                    inv0 = reg.vreinterpret(reg.vshl(reg.vsub(c_254, c0, mask=m32), 23, mask=m32), dt.float32)
                    inv1 = reg.vreinterpret(reg.vshl(reg.vsub(c_254, c1, mask=m32), 23, mask=m32), dt.float32)
                    z0 = reg.vmaxs(
                        reg.vmins(reg.vmul(r0, inv0, mask=m32), dt.float32(448.0), mask=m32),
                        dt.float32(-448.0),
                        mask=m32,
                    )
                    z1 = reg.vmaxs(
                        reg.vmins(reg.vmul(r1, inv1, mask=m32), dt.float32(448.0), mask=m32),
                        dt.float32(-448.0),
                        mask=m32,
                    )
                    reg.vstore_pack(
                        q_ub,
                        chk * 128 + 0,
                        reg.vcast(z0, dt.float8_e4m3fn, mask=m32, saturate=True),
                        m32,
                        pack_mode=reg.PackMode.B32_TO_B8,
                    )
                    reg.vstore_pack(
                        q_ub,
                        chk * 128 + 64,
                        reg.vcast(z1, dt.float8_e4m3fn, mask=m32, saturate=True),
                        m32,
                        pack_mode=reg.PackMode.B32_TO_B8,
                    )
                    reg.vstore_first(sf_ub, chk * 4 + 0, reg.vreinterpret_lanes(c0, dt.uint8))
                    reg.vstore_first(sf_ub, chk * 4 + 1, reg.vreinterpret_lanes(reg.vgather_reg(c0, hi_idx), dt.uint8))
                    reg.vstore_first(sf_ub, chk * 4 + 2, reg.vreinterpret_lanes(c1, dt.uint8))
                    reg.vstore_first(sf_ub, chk * 4 + 3, reg.vreinterpret_lanes(reg.vgather_reg(c1, hi_idx), dt.uint8))
                reg.vmem_bar(mode="vst_vld")
            vec_pipe_barrier(PIPE.ALL)
            mem_copy(
                from_tensor(x_mx8, dt.uint8, make_layout((1024,)), offset=tok * H + blk * 1024),
                from_tensor(q_ub, dt.uint8, make_layout((1024,))),
            )
            mem_copy(from_tensor(sx_mx8, dt.uint8, make_layout((32,)), offset=tok * (H // 32) + blk * 32), sf_ub)

    @jit
    def _gate_mm_dspark(x, weights, logits):
        # 32 logical owners: 4 N-tiles (n=32) x 8 K-splits (ck=640, step=160) -> (5, 1024) fp32.
        core = dt.int64(get_block_idx())
        set_mmad_direction("n")
        n, ck, step = 32, 640, 160
        for owner in d.range(core, TRACK_OWNERS, resident_aic):
            split = owner % 8
            col = (owner // 8) * n
            aa = Buffer(MemLoc.L1, dt.bfloat16, make_layout((16, ck)))
            bb = RingBuffer(MemLoc.L1, dt.bfloat16, make_layout((n, step)), depth=2)
            ax = Buffer(MemLoc.L0A, dt.bfloat16, make_layout((16, step)))
            bx = Buffer(MemLoc.L0B, dt.bfloat16, make_layout((n, step)))
            acc = Buffer(MemLoc.L0C, dt.float32, make_layout((16, n)))
            mem_copy(aa[:5, None], x[None, split * ck : (split + 1) * ck])
            for j in d.range(ck // step, unroll=4):
                mem_copy(
                    bb.next_write(),
                    weights[col : col + n, split * ck + j * step : split * ck + (j + 1) * step],
                    options=copy_options(l2_cache_ctl=4),
                )
                mem_copy(ax, tile_slice(aa, (16, step), (0, j)))
                mem_copy(bx, bb.next_read())
                matmul(acc, ax, bx, init=j == 0, unit_flag=3 if j == ck // step - 1 else 2)
            mem_copy(
                logits[None, split * 128 + col : split * 128 + col + n],
                acc[:5, None],
                options=copy_options(unit_flag=3),
            )
            cube_pipe_barrier(PIPE.ALL)

    @jit
    def _gate_topk_dspark(logits, text, visual, img, ids, prob, factor):
        # Exact 128E Top-3 sqrtsoftplus (9-term Horner poly matching bf16_mega_gate) + bias + tie-exact merge.
        row = dt.int64(get_block_idx()) * 2 + dt.int64(get_subblock_id())
        if is_aiv():
            saved = get_ctrl()
            set_ctrl(saved & ~((1 << 60) | (1 << 48)))
            xx = Buffer(MemLoc.UB, dt.float32, make_layout((1024,)))
            cb = Buffer(MemLoc.UB, dt.float32, make_layout((128,)))
            score = Buffer(MemLoc.UB, dt.float32, make_layout((128,)))
            rank = Buffer(MemLoc.UB, dt.float32, make_layout((128,)))
            tmp = Buffer(MemLoc.UB, dt.int32, make_layout((128,)))
            weights = Buffer(MemLoc.UB, dt.float32, make_layout((64,)))
            if row < 5:
                if scalar.load_bypass(img.ptr(row)) != 0:
                    mem_copy(cb, visual)
                else:
                    mem_copy(cb, text)
            BlockSync("all_cube_to_vec", flag_id=sync_contract.FP4_GATE_LOGITS).wait(PIPE.S)
            if row < 5:
                mem_copy(xx, logits[row : row + 1, 0:1024].reshape(1024))
                vec_pipe_barrier(PIPE.ALL)
                with vf(mode="simd"):
                    m = reg.full_mask()
                    take, _ = reg.update_mask(3, elem_bits=32)
                    one = reg.vdups(dt.float32(1), dtype=dt.float32)
                    for j in d.range(2, unroll=2):
                        o = j * 64
                        z0 = reg.vadd(reg.vload(xx, o), reg.vload(xx, 128 + o), mask=m)
                        z1 = reg.vadd(reg.vload(xx, 256 + o), reg.vload(xx, 384 + o), mask=m)
                        z2 = reg.vadd(reg.vload(xx, 512 + o), reg.vload(xx, 640 + o), mask=m)
                        z3 = reg.vadd(reg.vload(xx, 768 + o), reg.vload(xx, 896 + o), mask=m)
                        z = reg.vadd(reg.vadd(z0, z1, mask=m), reg.vadd(z2, z3, mask=m), mask=m)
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
                        reg.vstore(score, o, s, m)
                        reg.vstore(rank, o, reg.vadd(s, reg.vload(cb, o), mask=m), m)
                    reg.vmem_bar()
                    lanes = reg.varange(dt.int32(0), dt.int32)
                    zero = reg.vdups(dt.int32(0), dtype=dt.int32)
                    invalid = reg.vdups(dt.int32(127), dtype=dt.int32)
                    exclude = reg.vdups(dt.float32(-3e38), dtype=dt.float32)
                    ranks0 = reg.vload(rank, 0)
                    ranks1 = reg.vload(rank, 64)
                    ids0 = lanes
                    ids1 = reg.vadds(lanes, dt.int32(64), mask=m)
                    chosen = zero
                    for k in d.range(3, unroll=3):
                        c01 = reg.vge(ranks0, ranks1, mask=m)
                        best_val = reg.vselect(ranks0, ranks1, cond_mask=c01)
                        best_id = reg.vselect(ids0, ids1, cond_mask=c01)
                        peak = reg.vdup(reg.vreduce_max(best_val, mask=m), mask=m)
                        cand = reg.vselect(best_id, invalid, cond_mask=reg.veq(best_val, peak, mask=m))
                        idx = reg.vdup(reg.vreduce_min(cand, mask=m), mask=m)
                        chosen = reg.vselect(idx, chosen, cond_mask=reg.veqs(lanes, dt.int32(k), mask=m))
                        ranks0 = reg.vselect(exclude, ranks0, cond_mask=reg.veq(ids0, idx, mask=m))
                        ranks1 = reg.vselect(exclude, ranks1, cond_mask=reg.veq(ids1, idx, mask=m))
                    val = reg.vgather(score, reg.vreinterpret(chosen, dt.uint32), mask=take)
                    denom = reg.vadds(reg.vdup(reg.vreduce_sum(val, mask=take), mask=m), dt.float32(1e-20), mask=m)
                    gain = reg.vmuls(reg.vdiv(val, denom, mask=take), factor, mask=take)
                    reg.vstore(weights, 0, gain, take)
                    reg.vstore_interleave(tmp, 0, chosen, zero)
                vec_pipe_barrier(PIPE.ALL)
                mem_copy(prob[row * 3 : row * 3 + 3], weights[:3])
                mem_copy(ids[row * 3 : row * 3 + 3], from_tensor(tmp, dt.int64, make_layout((3,)), data_format="nd"))
            set_ctrl(saved)

    @jit
    def _gate_mm_compact(x, weights, logits, fast_gate: Constexpr[bool]):
        core = dt.int64(get_block_idx())
        set_mmad_direction("n")
        if d.const_expr(fast_gate):
            n, ck, step = 48, 1280, 320
            for owner in d.range(core, TRACK_OWNERS, resident_aic):
                split = owner % 4
                col = (owner // 4) * n
                aa = Buffer(MemLoc.L1, dt.bfloat16, make_layout((16, ck)))
                bb = RingBuffer(MemLoc.L1, dt.bfloat16, make_layout((n, step)), depth=2)
                ax = Buffer(MemLoc.L0A, dt.bfloat16, make_layout((16, step)))
                bx = Buffer(MemLoc.L0B, dt.bfloat16, make_layout((n, step)))
                acc = Buffer(MemLoc.L0C, dt.float32, make_layout((16, n)))
                mem_copy(aa[:6, None], x[None, split * ck : (split + 1) * ck])
                for j in d.range(ck // step, unroll=4):
                    mem_copy(
                        bb.next_write(),
                        weights[col : col + n, split * ck + j * step : split * ck + (j + 1) * step],
                        options=copy_options(l2_cache_ctl=4),
                    )
                    mem_copy(ax, tile_slice(aa, (16, step), (0, j)))
                    mem_copy(bx, bb.next_read())
                    matmul(acc, ax, bx, init=j == 0, unit_flag=3 if j == ck // step - 1 else 2)
                mem_copy(
                    logits[None, split * 384 + col : split * 384 + col + n],
                    acc[:6, None],
                    options=copy_options(unit_flag=3),
                )
                cube_pipe_barrier(PIPE.ALL)
        else:
            n, ck, step = 128, 640, 160
            if core < 24:
                split = core % 8
                col = (core // 8) * n
                aa = Buffer(MemLoc.L1, dt.bfloat16, make_layout((16, ck)))
                bb = RingBuffer(MemLoc.L1, dt.bfloat16, make_layout((n, step)), depth=2)
                ax = Buffer(MemLoc.L0A, dt.bfloat16, make_layout((16, step)))
                bx = Buffer(MemLoc.L0B, dt.bfloat16, make_layout((n, step)))
                acc = Buffer(MemLoc.L0C, dt.float32, make_layout((16, n)))
                mem_copy(aa[:6, None], x[None, split * ck : (split + 1) * ck])
                for j in d.range(ck // step, unroll=4):
                    mem_copy(
                        bb.next_write(),
                        weights[col : col + n, split * ck + j * step : split * ck + (j + 1) * step],
                        options=copy_options(l2_cache_ctl=4),
                    )
                    mem_copy(ax, tile_slice(aa, (16, step), (0, j)))
                    mem_copy(bx, bb.next_read())
                    matmul(acc, ax, bx, init=j == 0, unit_flag=3 if j == ck // step - 1 else 2)
                mem_copy(
                    logits[None, split * 384 + col : split * 384 + col + n],
                    acc[:6, None],
                    options=copy_options(unit_flag=3),
                )

    @jit
    def _phase_sh_w13_24c(x_mx8, sx_mx8, a, sa, gu_s_part, wait_dq: Constexpr[bool] = False):
        set_mmad_direction("n")
        core = dt.int64(get_block_idx())
        a_s = Buffer(MemLoc.L1, dt.float8_e4m3fn, make_layout((16, 1280)))
        sa_s = Buffer(MemLoc.L1, dt.float8_e8m0, make_layout((40, 16))).permute(1, 0)
        wshare = Buffer(MemLoc.L1, dt.float8_e4m3fn, make_layout((96, 1280)))
        sw_s = Buffer(MemLoc.L1, dt.float8_e8m0, make_layout((40, 96)))
        ax_s = Buffer(MemLoc.L0A, dt.float8_e4m3fn, make_layout((16, 640)))
        bx_s = Buffer(MemLoc.L0B, dt.float8_e4m3fn, make_layout((96, 640)))
        d_acc = Buffer(MemLoc.L0C, dt.float32, make_layout((16, 96)))
        if is_aic():
            if core < 24:
                tile_id = core // 4
                ks = core % 4
                src_sc = (
                    from_tensor(
                        sa,
                        dt.float8_e8m0,
                        make_layout((20, 96, 2)),
                        offset=tile_id * H * 3 + ks * 40 * 96,
                        data_format="nd",
                    )
                    .permute(0, 2, 1)
                    .flatten(0, 1)
                )
                mem_copy(sw_s, src_sc, options=copy_options(l2_cache_ctl=4))
                w_src = from_tensor(a, dt.uint8, make_layout((96 * 1280,)), offset=tile_id * 96 * H + ks * 96 * 1280)
                mem_copy(
                    from_tensor(wshare, dt.uint8, make_layout((96 * 1280,)), data_format="nd"),
                    w_src,
                    options=copy_options(l2_cache_ctl=4),
                )
            if d.const_expr(wait_dq):
                BlockSync("all_vec_to_cube", flag_id=sync_contract.STANDALONE_FP4_ACTIVATION_READY).wait(PIPE.S)
            if core < 24:
                tile_id = core // 4
                ks = core % 4
                mem_copy(a_s[:t_dim, None], x_mx8[:t_dim, ks * 1280 : (ks + 1) * 1280].view(dtype=dt.float8_e4m3fn))
                mem_copy(sa_s[:t_dim, None], sx_mx8[:t_dim, ks * 40 : (ks + 1) * 40].view(dtype=dt.float8_e8m0))
                for kb in d.range(2):
                    mem_copy(
                        ax_s,
                        tile_slice(a_s, (16, 640), (0, kb)),
                        options=copy_options(mx_scale=tile_slice(sa_s, (16, 20), (0, kb))),
                    )
                    mem_copy(
                        bx_s,
                        tile_slice(wshare, (96, 640), (0, kb)),
                        options=copy_options(mx_scale=tile_slice(sw_s, (20, 96), (kb, 0))),
                    )
                    matmul(d_acc, ax_s, bx_s, init=(kb == 0), mx_mode=True, unit_flag=3 if kb == 1 else 2)
                mem_copy(
                    gu_s_part[ks * t_dim : (ks + 1) * t_dim, tile_id * 96 : (tile_id + 1) * 96],
                    d_acc[:t_dim, None],
                    options=copy_options(unit_flag=3),
                )
            if d.const_expr(use_pramp_core):
                cube_sync_notify(PIPE.MTE1, PIPE.MTE2, 1)
                cube_sync_wait(PIPE.MTE1, PIPE.MTE2, 1)
                cube_sync_notify(PIPE.FIXPIPE, PIPE.M, 1)
                cube_sync_wait(PIPE.FIXPIPE, PIPE.M, 1)
            else:
                cube_pipe_barrier(PIPE.ALL)

    @jit
    def _up_run_subtile(
        work,
        sub,
        sub_n: Constexpr[int],
        meta_gm,
        a_l1,
        sa_l1,
        w13,
        s13,
        gu4,
        w_l1,
        sw_l1,
        ax,
        bx,
        acc0,
        acc1,
    ):
        u = work // 6
        col = work % 6
        desc = dt.int64(scalar.load_bypass(meta_gm.ptr(1 + u)))
        expert = desc & 0x3FF
        tmask = (desc >> 10) & 0x3F
        et = expert * 6 + col
        need0 = (tmask & 0x0F) != 0
        need1 = (tmask & 0x30) != 0
        ck_b = UP_TILE * UP_CHUNK // 2
        w_base = et * (UP_TILE * H // 2) + sub * sub_n * 32
        sw_dst = sw_l1.next_write()
        sw_sub = from_tensor(sw_dst, dt.float8_e8m0, make_layout((H // 32, sub_n)))
        sw_src = (
            from_tensor(
                s13,
                dt.float8_e8m0,
                make_layout((H // 64, sub_n, 2), stride=(UP_TILE * 2, 2, 1)),
                offset=et * (H // 32) * UP_TILE + sub * sub_n * 2,
                data_format="nd",
            )
            .permute(0, 2, 1)
            .flatten(0, 1)
        )
        mem_copy(sw_sub, sw_src, options=copy_options(l2_cache_ctl=4))
        for ch_p in d.range(3):
            w_sl = w_l1.next_write()
            mem_copy(
                from_tensor(w_sl, dt.uint8, make_layout((20, sub_n * 32)), data_format="nd"),
                from_tensor(
                    w13,
                    dt.uint8,
                    make_layout((20, sub_n * 32), stride=(UP_TILE * 32, 1)),
                    offset=w_base + ch_p * ck_b,
                    data_format="nd",
                ),
                options=copy_options(l2_cache_ctl=4),
            )
        sw_cur = from_tensor(sw_l1.next_read(), dt.float8_e8m0, make_layout((H // 32, sub_n)))
        acc0_s = from_tensor(acc0, dt.float32, make_layout((16, sub_n)))
        acc1_s = from_tensor(acc1, dt.float32, make_layout((16, sub_n)))
        for ch in d.range(4):
            w_cur = from_tensor(w_l1.next_read(), dt.fp4x2_e2m1, make_layout((sub_n, UP_CHUNK)))
            for st in d.range(2):
                k_idx = ch * 2 + st
                bx_w = from_tensor(bx.next_write(), dt.fp4x2_e2m1, make_layout((sub_n, UP_STEP)))
                mem_copy(
                    bx_w,
                    tile_slice(w_cur, (sub_n, UP_STEP), (0, st)),
                    options=copy_options(mx_scale=tile_slice(sw_cur, (UP_STEP // 32, sub_n), (k_idx, 0))),
                )
                bx_r = from_tensor(bx.next_read(), dt.fp4x2_e2m1, make_layout((sub_n, UP_STEP)))
                if need0:
                    mem_copy(
                        ax.next_write(),
                        tile_slice(a_l1, (16, UP_STEP), (0, k_idx)),
                        options=copy_options(mx_scale=tile_slice(sa_l1, (16, UP_STEP // 32), (0, k_idx))),
                    )
                    matmul(
                        acc0_s, ax.next_read(), bx_r, init=(k_idx == 0), mx_mode=True, unit_flag=3 if k_idx == 7 else 2
                    )
                if need1:
                    mem_copy(
                        ax.next_write(),
                        tile_slice(a_l1, (16, UP_STEP), (1, k_idx)),
                        options=copy_options(mx_scale=tile_slice(sa_l1, (16, UP_STEP // 32), (1, k_idx))),
                    )
                    matmul(
                        acc1_s, ax.next_read(), bx_r, init=(k_idx == 0), mx_mode=True, unit_flag=3 if k_idx == 7 else 2
                    )
            if ch == 0:
                w_sl = w_l1.next_write()
                mem_copy(
                    from_tensor(w_sl, dt.uint8, make_layout((20, sub_n * 32)), data_format="nd"),
                    from_tensor(
                        w13,
                        dt.uint8,
                        make_layout((20, sub_n * 32), stride=(UP_TILE * 32, 1)),
                        offset=w_base + 3 * ck_b,
                        data_format="nd",
                    ),
                    options=copy_options(l2_cache_ctl=4),
                )
        c0 = col * UP_TILE + sub * sub_n
        if need0:
            mem_copy(
                gu4[u * t_dim * S_VAL : u * t_dim * S_VAL + 4 * S_VAL, c0 : c0 + sub_n],
                acc0_s[: 4 * S_VAL, None],
                options=copy_options(unit_flag=3),
            )
        if need1:
            mem_copy(
                gu4[u * t_dim * S_VAL + 4 * S_VAL : (u + 1) * t_dim * S_VAL, c0 : c0 + sub_n],
                acc1_s[: (t_dim - 4) * S_VAL, None],
                options=copy_options(unit_flag=3),
            )

    @jit
    def _phase_up_fp4_dedup(meta_gm, x_fp4, sx_fp4, w13, s13, gu4, transfer9_a, transfer9_b, fence_in=None):
        core = dt.int64(get_block_idx())
        a_l1 = Buffer(MemLoc.L1, dt.fp4x2_e2m1, make_layout((32, H)))
        sa_l1 = Buffer(MemLoc.L1, dt.float8_e8m0, make_layout((H // 32, 32))).permute(1, 0)
        w_l1 = RingBuffer(MemLoc.L1, dt.fp4x2_e2m1, make_layout((UP_TILE, UP_CHUNK)), depth=3)
        sw_l1 = RingBuffer(MemLoc.L1, dt.float8_e8m0, make_layout((H // 32, UP_TILE)), depth=2)
        ax = RingBuffer(MemLoc.L0A, dt.fp4x2_e2m1, make_layout((16, UP_STEP)), depth=2)
        bx = RingBuffer(MemLoc.L0B, dt.fp4x2_e2m1, make_layout((UP_TILE, UP_STEP)), depth=2)
        acc0 = Buffer(MemLoc.L0C, dt.float32, make_layout((16, UP_TILE)))
        acc1 = Buffer(MemLoc.L0C, dt.float32, make_layout((16, UP_TILE)))
        if is_aic():
            set_mmad_direction("n")
            set_fp32_mode()
            enable_fp8()
            x_fp4_v = from_tensor(x_fp4, dt.fp4x2_e2m1, make_layout((t_dim * S_VAL, H)))
            if d.const_expr(S_VAL == 2):
                mem_copy(a_l1[: t_dim * 2, None], x_fp4_v[: t_dim * 2, None])
                mem_copy(sa_l1[: t_dim * 2, None], sx_fp4[: t_dim * 2, None].view(dtype=dt.float8_e8m0))
            elif d.const_expr(S_VAL == 3):
                mem_copy(a_l1[:12, None], x_fp4_v[:12, None])
                mem_copy(sa_l1[:12, None], sx_fp4[:12, None].view(dtype=dt.float8_e8m0))
                mem_copy(a_l1[16 : 16 + (t_dim - 4) * 3, None], x_fp4_v[12 : t_dim * 3, None])
                mem_copy(
                    sa_l1[16 : 16 + (t_dim - 4) * 3, None], sx_fp4[12 : t_dim * 3, None].view(dtype=dt.float8_e8m0)
                )
            else:
                mem_copy(a_l1[: t_dim * 4, None], x_fp4_v[: t_dim * 4, None])
                mem_copy(sa_l1[: t_dim * 4, None], sx_fp4[: t_dim * 4, None].view(dtype=dt.float8_e8m0))
            if d.const_expr(fence_in is not None):
                fence_in.wait(PIPE.S)
            num_u = dt.int64(scalar.load_bypass(meta_gm.ptr(0)))
            if d.const_expr(draft):
                mid_u = dt.int64(5) if num_u >= 10 else (num_u >> 1)
            else:
                if d.const_expr(use_midu_bal):
                    mid_u = (
                        dt.int64(16)
                        if num_u >= 28
                        else (
                            dt.int64(10)
                            if num_u >= 22
                            else ((((num_u * 6) // TRACK_OWNERS) * TRACK_OWNERS) // 6 if num_u >= 11 else (num_u >> 1))
                        )
                    )
                    if mid_u >= num_u:
                        mid_u = num_u >> 1
                else:
                    mid_u = (((num_u * 6) // TRACK_OWNERS) * TRACK_OWNERS) // 6 if num_u >= 11 else (num_u >> 1)
                    if mid_u >= num_u:
                        mid_u = num_u >> 1
            for wv in range(2):
                w_beg = dt.int64(0) if wv == 0 else (mid_u * 6)
                w_end = (mid_u * 6) if wv == 0 else (num_u * 6)
                n_tiles = w_end - w_beg
                rem_t = n_tiles % TRACK_OWNERS
                do_tail_split = d.const_expr(use_tsplit) and (rem_t > 0) and (rem_t <= 16)
                loop_end = (w_end - rem_t) if do_tail_split else w_end
                for work in range(w_beg + core, loop_end, resident_aic):
                    u = work // 6
                    col = work % 6
                    desc = dt.int64(scalar.load_bypass(meta_gm.ptr(1 + u)))
                    expert = desc & 0x3FF
                    tmask = (desc >> 10) & 0x3F
                    et = expert * 6 + col
                    if d.const_expr(use_pramp_core and S_VAL != 2):
                        # Preload all three W13 slots for P-Ramp without extra buffers.
                        # upfront so MTE2 saturates HBM bandwidth, then issue ch=3 immediately after ch=0 consumes.
                        need0 = (tmask & 0x0F) != 0
                        need1 = (tmask & 0x30) != 0
                        w_base = et * (UP_TILE * H // 2)
                        ck_b = UP_TILE * UP_CHUNK // 2
                        mem_copy(
                            from_tensor(w_l1.next_write(), dt.uint8, make_layout((ck_b,)), data_format="nd"),
                            from_tensor(w13, dt.uint8, make_layout((ck_b,)), offset=w_base),
                            options=copy_options(l2_cache_ctl=4),
                        )
                        sw_src = (
                            from_tensor(
                                s13,
                                dt.float8_e8m0,
                                make_layout((H // 64, UP_TILE, 2)),
                                offset=et * (H // 32) * UP_TILE,
                                data_format="nd",
                            )
                            .permute(0, 2, 1)
                            .flatten(0, 1)
                        )
                        mem_copy(sw_l1.next_write(), sw_src, options=copy_options(l2_cache_ctl=4))
                        for ch_p in d.range(1, 3):
                            mem_copy(
                                from_tensor(w_l1.next_write(), dt.uint8, make_layout((ck_b,)), data_format="nd"),
                                from_tensor(w13, dt.uint8, make_layout((ck_b,)), offset=w_base + ch_p * ck_b),
                                options=copy_options(l2_cache_ctl=4),
                            )
                        sw_cur = sw_l1.next_read()
                        for ch in d.range(4):
                            w_cur = w_l1.next_read()
                            for st in d.range(2):
                                k_idx = ch * 2 + st
                                mem_copy(
                                    bx.next_write(),
                                    tile_slice(w_cur, (UP_TILE, UP_STEP), (0, st)),
                                    options=copy_options(
                                        mx_scale=tile_slice(sw_cur, (UP_STEP // 32, UP_TILE), (k_idx, 0))
                                    ),
                                )
                                bx_r = bx.next_read()
                                if need0:
                                    mem_copy(
                                        ax.next_write(),
                                        tile_slice(a_l1, (16, UP_STEP), (0, k_idx)),
                                        options=copy_options(
                                            mx_scale=tile_slice(sa_l1, (16, UP_STEP // 32), (0, k_idx))
                                        ),
                                    )
                                    matmul(
                                        acc0,
                                        ax.next_read(),
                                        bx_r,
                                        init=(k_idx == 0),
                                        mx_mode=True,
                                        unit_flag=3 if k_idx == 7 else 2,
                                    )
                                if need1:
                                    mem_copy(
                                        ax.next_write(),
                                        tile_slice(a_l1, (16, UP_STEP), (1, k_idx)),
                                        options=copy_options(
                                            mx_scale=tile_slice(sa_l1, (16, UP_STEP // 32), (1, k_idx))
                                        ),
                                    )
                                    matmul(
                                        acc1,
                                        ax.next_read(),
                                        bx_r,
                                        init=(k_idx == 0),
                                        mx_mode=True,
                                        unit_flag=3 if k_idx == 7 else 2,
                                    )
                            if ch == 0:
                                mem_copy(
                                    from_tensor(w_l1.next_write(), dt.uint8, make_layout((ck_b,)), data_format="nd"),
                                    from_tensor(w13, dt.uint8, make_layout((ck_b,)), offset=w_base + 3 * ck_b),
                                    options=copy_options(l2_cache_ctl=4),
                                )
                        if need0:
                            mem_copy(
                                gu4[
                                    u * t_dim * S_VAL : u * t_dim * S_VAL + 4 * S_VAL,
                                    col * UP_TILE : (col + 1) * UP_TILE,
                                ],
                                acc0[: 4 * S_VAL, None],
                                options=copy_options(unit_flag=3),
                            )
                        if need1:
                            mem_copy(
                                gu4[
                                    u * t_dim * S_VAL + 4 * S_VAL : (u + 1) * t_dim * S_VAL,
                                    col * UP_TILE : (col + 1) * UP_TILE,
                                ],
                                acc1[: (t_dim - 4) * S_VAL, None],
                                options=copy_options(unit_flag=3),
                            )
                    else:
                        sw_src = (
                            from_tensor(
                                s13,
                                dt.float8_e8m0,
                                make_layout((H // 64, UP_TILE, 2)),
                                offset=et * (H // 32) * UP_TILE,
                                data_format="nd",
                            )
                            .permute(0, 2, 1)
                            .flatten(0, 1)
                        )
                        mem_copy(sw_l1.next_write(), sw_src, options=copy_options(l2_cache_ctl=4))
                        sw_cur = sw_l1.next_read()
                        if d.const_expr(S_VAL == 2):
                            for ch in range(4):
                                w_src = from_tensor(
                                    w13,
                                    dt.uint8,
                                    make_layout((UP_TILE * UP_CHUNK // 2,)),
                                    offset=et * (UP_TILE * H // 2) + ch * (UP_TILE * UP_CHUNK // 2),
                                )
                                mem_copy(
                                    from_tensor(
                                        w_l1.next_write(),
                                        dt.uint8,
                                        make_layout((UP_TILE * UP_CHUNK // 2,)),
                                        data_format="nd",
                                    ),
                                    w_src,
                                    options=copy_options(l2_cache_ctl=4),
                                )
                                w_cur = w_l1.next_read()
                                for st in range(2):
                                    k_idx = ch * 2 + st
                                    mem_copy(
                                        ax.next_write(),
                                        tile_slice(a_l1, (16, UP_STEP), (0, k_idx)),
                                        options=copy_options(
                                            mx_scale=tile_slice(sa_l1, (16, UP_STEP // 32), (0, k_idx))
                                        ),
                                    )
                                    mem_copy(
                                        bx.next_write(),
                                        tile_slice(w_cur, (UP_TILE, UP_STEP), (0, st)),
                                        options=copy_options(
                                            mx_scale=tile_slice(sw_cur, (UP_STEP // 32, UP_TILE), (k_idx, 0))
                                        ),
                                    )
                                    matmul(
                                        acc0,
                                        ax.next_read(),
                                        bx.next_read(),
                                        init=(k_idx == 0),
                                        mx_mode=True,
                                        unit_flag=3 if k_idx == 7 else 2,
                                    )
                            mem_copy(
                                gu4[u * t_dim * 2 : (u + 1) * t_dim * 2, col * UP_TILE : (col + 1) * UP_TILE],
                                acc0[: t_dim * 2, None],
                                options=copy_options(unit_flag=3),
                            )
                        else:
                            need0 = (tmask & 0x0F) != 0
                            need1 = (tmask & 0x30) != 0
                            for ch in range(4):
                                w_src = from_tensor(
                                    w13,
                                    dt.uint8,
                                    make_layout((UP_TILE * UP_CHUNK // 2,)),
                                    offset=et * (UP_TILE * H // 2) + ch * (UP_TILE * UP_CHUNK // 2),
                                )
                                mem_copy(
                                    from_tensor(
                                        w_l1.next_write(),
                                        dt.uint8,
                                        make_layout((UP_TILE * UP_CHUNK // 2,)),
                                        data_format="nd",
                                    ),
                                    w_src,
                                    options=copy_options(l2_cache_ctl=4),
                                )
                                w_cur = w_l1.next_read()
                                for st in range(2):
                                    k_idx = ch * 2 + st
                                    mem_copy(
                                        bx.next_write(),
                                        tile_slice(w_cur, (UP_TILE, UP_STEP), (0, st)),
                                        options=copy_options(
                                            mx_scale=tile_slice(sw_cur, (UP_STEP // 32, UP_TILE), (k_idx, 0))
                                        ),
                                    )
                                    bx_r = bx.next_read()
                                    if need0:
                                        mem_copy(
                                            ax.next_write(),
                                            tile_slice(a_l1, (16, UP_STEP), (0, k_idx)),
                                            options=copy_options(
                                                mx_scale=tile_slice(sa_l1, (16, UP_STEP // 32), (0, k_idx))
                                            ),
                                        )
                                        matmul(
                                            acc0,
                                            ax.next_read(),
                                            bx_r,
                                            init=(k_idx == 0),
                                            mx_mode=True,
                                            unit_flag=3 if k_idx == 7 else 2,
                                        )
                                    if need1:
                                        mem_copy(
                                            ax.next_write(),
                                            tile_slice(a_l1, (16, UP_STEP), (1, k_idx)),
                                            options=copy_options(
                                                mx_scale=tile_slice(sa_l1, (16, UP_STEP // 32), (1, k_idx))
                                            ),
                                        )
                                        matmul(
                                            acc1,
                                            ax.next_read(),
                                            bx_r,
                                            init=(k_idx == 0),
                                            mx_mode=True,
                                            unit_flag=3 if k_idx == 7 else 2,
                                        )
                            if need0:
                                mem_copy(
                                    gu4[
                                        u * t_dim * S_VAL : u * t_dim * S_VAL + 4 * S_VAL,
                                        col * UP_TILE : (col + 1) * UP_TILE,
                                    ],
                                    acc0[: 4 * S_VAL, None],
                                    options=copy_options(unit_flag=3),
                                )
                            if need1:
                                mem_copy(
                                    gu4[
                                        u * t_dim * S_VAL + 4 * S_VAL : (u + 1) * t_dim * S_VAL,
                                        col * UP_TILE : (col + 1) * UP_TILE,
                                    ],
                                    acc1[: (t_dim - 4) * S_VAL, None],
                                    options=copy_options(unit_flag=3),
                                )
                if d.const_expr(use_tsplit):
                    if rem_t > 0 and rem_t <= 10:
                        for owner in range(core, rem_t * 3, resident_aic):
                            _up_run_subtile(
                                loop_end + (owner // 3),
                                owner % 3,
                                32,
                                meta_gm,
                                a_l1,
                                sa_l1,
                                w13,
                                s13,
                                gu4,
                                w_l1,
                                sw_l1,
                                ax,
                                bx,
                                acc0,
                                acc1,
                            )
                    elif rem_t > 10 and rem_t <= 16:
                        for owner in range(core, rem_t * 2, resident_aic):
                            _up_run_subtile(
                                loop_end + (owner // 2),
                                owner % 2,
                                48,
                                meta_gm,
                                a_l1,
                                sa_l1,
                                w13,
                                s13,
                                gu4,
                                w_l1,
                                sw_l1,
                                ax,
                                bx,
                                acc0,
                                acc1,
                            )
                if d.const_expr(not use_pramp_core) or wv == 1:
                    cube_pipe_barrier(PIPE.ALL)
                if wv == 0:
                    transfer9_a.arrive(PIPE.FIXPIPE)
                else:
                    transfer9_b.arrive(PIPE.FIXPIPE)

    @jit
    def _phase_sh_w2_and_dn_fp4_dedup(
        q_s,
        sf_s,
        z,
        sz,
        shared,
        sh_q_ready,
        meta_gm,
        q4,
        sf4,
        w2,
        s2,
        part24,
        transfer10_a,
        transfer10_b,
        window=None,
        rank_id=None,
        wave0_push: Constexpr[bool] = False,
        n1_full_ep: Constexpr[bool] = False,
    ):
        core = dt.int64(get_block_idx())
        lane = dt.int64(get_subblock_id())
        a_l1_dn = Buffer(MemLoc.L1, dt.fp4x2_e2m1, make_layout((160, KP)))
        sa_l1 = Buffer(MemLoc.L1, dt.float8_e8m0, make_layout((KP // 32, 160))).permute(1, 0)
        w_l1 = RingBuffer(MemLoc.L1, dt.fp4x2_e2m1, make_layout((DN_BIG, KP)), depth=3)
        sw_l1 = RingBuffer(MemLoc.L1, dt.float8_e8m0, make_layout((KP // 32, DN_BIG)), depth=2)
        ax_fp8 = Buffer(MemLoc.L0A, dt.float8_e4m3fn, make_layout((16, KP)))
        bx_fp4 = RingBuffer(MemLoc.L0B, dt.fp4x2_e2m1, make_layout((DN_SUB, KP)), depth=2)
        acc_c = RingBuffer(MemLoc.L0C, dt.float32, make_layout((16, DN_SUB)), depth=2)
        ep_ub = RingBuffer(MemLoc.UB, dt.float32, make_layout((16, DN_SUB)), depth=2 if n1_full_ep else 4)
        if is_aic():
            set_mmad_direction("n")
            set_fp32_mode()
            enable_fp8()
            if d.const_expr(not routed_only):
                sh_q_ready.wait(PIPE.S)
                for owner in range(core, TRACK_OWNERS, resident_aic):
                    w_sh_slot = w_l1.next_write()
                    sw_sh_slot = sw_l1.next_write()
                    sh_sc_src = (
                        from_tensor(
                            sz,
                            dt.float8_e8m0,
                            make_layout((KP // 64, 160, 2)),
                            offset=owner * (KP // 32) * 160,
                            data_format="nd",
                        )
                        .permute(0, 2, 1)
                        .flatten(0, 1)
                    )
                    mem_copy(
                        tile_slice(sw_sh_slot, (KP // 32, 160), (0, 0)), sh_sc_src, options=copy_options(l2_cache_ctl=4)
                    )
                    sf_share = tile_slice(sw_l1.next_read(), (KP // 32, 160), (0, 0))
                    mem_copy(
                        from_tensor(w_sh_slot, dt.uint8, make_layout((160 * KP,)), data_format="nd"),
                        from_tensor(z, dt.uint8, make_layout((160 * KP,)), offset=owner * 160 * KP),
                        options=copy_options(l2_cache_ctl=4),
                    )
                    w_sh_cur = from_tensor(w_l1.next_read(), dt.float8_e4m3fn, make_layout((160, KP)))
                    a_l1_fp8 = from_tensor(a_l1_dn, dt.float8_e4m3fn, make_layout((16, KP)))
                    mem_copy(a_l1_fp8[:t_dim, None], q_s.view(dtype=dt.float8_e4m3fn))
                    mem_copy(sa_l1[:t_dim, None], sf_s.view(dtype=dt.float8_e8m0))
                    mem_copy(ax_fp8, a_l1_fp8, options=copy_options(mx_scale=tile_slice(sa_l1, (16, KP // 32), (0, 0))))
                    ax_sh = ax_fp8
                    for side in range(2):
                        bx_sw = from_tensor(bx_fp4.next_write(), dt.float8_e4m3fn, make_layout((80, KP)))
                        mem_copy(
                            bx_sw,
                            tile_slice(w_sh_cur, (80, KP), (side, 0)),
                            options=copy_options(mx_scale=tile_slice(sf_share, (KP // 32, 80), (0, side))),
                        )
                        bx_sr = from_tensor(bx_fp4.next_read(), dt.float8_e4m3fn, make_layout((80, KP)))
                        acc_sw = tile_slice(acc_c.next_write(), (16, 80), (0, 0))
                        matmul(acc_sw, ax_sh, bx_sr, init=True, mx_mode=True, unit_flag=3)
                        d_off = owner * 160 + side * 80
                        mem_copy(
                            shared[:t_dim, d_off : d_off + 80],
                            tile_slice(acc_c.next_read(), (16, 80), (0, 0))[:t_dim, None],
                            options=copy_options(unit_flag=3),
                        )
                    cube_pipe_barrier(PIPE.ALL)
            if d.const_expr(use_dn_pramp):
                cube_sync_notify(PIPE.MTE1, PIPE.MTE2, 1)
                cube_sync_wait(PIPE.MTE1, PIPE.MTE2, 1)
            else:
                cube_pipe_barrier(PIPE.ALL)

            num_u = dt.int64(scalar.load_bypass(meta_gm.ptr(0)))
            if d.const_expr(draft):
                mid_u = dt.int64(5) if num_u >= 10 else (num_u >> 1)
            else:
                if d.const_expr(use_midu_bal):
                    mid_u = (
                        dt.int64(16)
                        if num_u >= 28
                        else (
                            dt.int64(10)
                            if num_u >= 22
                            else ((((num_u * 6) // TRACK_OWNERS) * TRACK_OWNERS) // 6 if num_u >= 11 else (num_u >> 1))
                        )
                    )
                    if mid_u >= num_u:
                        mid_u = num_u >> 1
                else:
                    mid_u = (((num_u * 6) // TRACK_OWNERS) * TRACK_OWNERS) // 6 if num_u >= 11 else (num_u >> 1)
                    if mid_u >= num_u:
                        mid_u = num_u >> 1
            # All supported grids are multiples of four. Each Cube reuses
            # its ordered expert subset for every 320-column job, even when
            # it owns work in only the second half of the output.
            c_in_span = core % 4
            n_a = ((mid_u - c_in_span + 3) // 4) if mid_u > c_in_span else dt.int64(0)
            n_tot = ((num_u - c_in_span + 3) // 4) if num_u > c_in_span else dt.int64(0)
            transfer10_a.wait(PIPE.S)
            for idx in range(n_a):
                u_p = c_in_span + idx * 4
                mem_copy(
                    tile_slice(a_l1_dn, (16, KP), (idx, 0)),
                    from_tensor(q4, dt.fp4x2_e2m1, make_layout((16, KP)), offset=u_p * 16 * (KP // 2)),
                )
                mem_copy(
                    tile_slice(sa_l1, (16, KP // 32), (idx, 0)),
                    sf4[u_p * 16 : u_p * 16 + 16, : KP // 32].view(dtype=dt.float8_e8m0),
                )
            transfer10_b.wait(PIPE.S)
            for idx in range(n_a, n_tot):
                u_p = c_in_span + idx * 4
                mem_copy(
                    tile_slice(a_l1_dn, (16, KP), (idx, 0)),
                    from_tensor(q4, dt.fp4x2_e2m1, make_layout((16, KP)), offset=u_p * 16 * (KP // 2)),
                )
                mem_copy(
                    tile_slice(sa_l1, (16, KP // 32), (idx, 0)),
                    sf4[u_p * 16 : u_p * 16 + 16, : KP // 32].view(dtype=dt.float8_e8m0),
                )
            for job in range(core, 2 * TRACK_OWNERS, resident_aic):
                col_big = job // 4
                if d.const_expr(use_dn_pramp):
                    pf_n = n_tot if n_tot < 2 else dt.int64(2)
                    for p_i in range(pf_n):
                        u_f = c_in_span + p_i * 4
                        et_f = (dt.int64(scalar.load_bypass(meta_gm.ptr(1 + u_f))) & 0x3FF) * 16 + col_big
                        mem_copy(
                            from_tensor(w_l1.next_write(), dt.uint8, make_layout((DN_TILE_BYTES,)), data_format="nd"),
                            from_tensor(w2, dt.uint8, make_layout((DN_TILE_BYTES,)), offset=et_f * DN_TILE_BYTES),
                            options=copy_options(l2_cache_ctl=4),
                        )
                        sw_f = (
                            from_tensor(
                                s2,
                                dt.float8_e8m0,
                                make_layout((KP // 64, DN_BIG, 2)),
                                offset=et_f * (KP // 32) * DN_BIG,
                                data_format="nd",
                            )
                            .permute(0, 2, 1)
                            .flatten(0, 1)
                        )
                        mem_copy(sw_l1.next_write(), sw_f, options=copy_options(l2_cache_ctl=4))
                    for idx in range(n_tot):
                        w_cur = w_l1.next_read()
                        sw_cur = sw_l1.next_read()
                        ax_r = from_tensor(ax_fp8, dt.fp4x2_e2m1, make_layout((16, KP)))
                        mem_copy(
                            ax_r,
                            tile_slice(a_l1_dn, (16, KP), (idx, 0)),
                            options=copy_options(mx_scale=tile_slice(sa_l1, (16, KP // 32), (idx, 0))),
                        )
                        for s in range(2):
                            mem_copy(
                                bx_fp4.next_write(),
                                tile_slice(w_cur, (DN_SUB, KP), (s, 0)),
                                options=copy_options(mx_scale=tile_slice(sw_cur, (KP // 32, DN_SUB), (0, s))),
                            )
                            matmul(acc_c.next_write(), ax_r, bx_fp4.next_read(), init=True, mx_mode=True, unit_flag=3)
                            mem_copy(ep_ub.next_write(), acc_c.next_read(), options=copy_options(unit_flag=3))
                        if idx + 2 < n_tot:
                            u_n = c_in_span + (idx + 2) * 4
                            et_n = (dt.int64(scalar.load_bypass(meta_gm.ptr(1 + u_n))) & 0x3FF) * 16 + col_big
                            mem_copy(
                                from_tensor(
                                    w_l1.next_write(), dt.uint8, make_layout((DN_TILE_BYTES,)), data_format="nd"
                                ),
                                from_tensor(w2, dt.uint8, make_layout((DN_TILE_BYTES,)), offset=et_n * DN_TILE_BYTES),
                                options=copy_options(l2_cache_ctl=4),
                            )
                            sw_n = (
                                from_tensor(
                                    s2,
                                    dt.float8_e8m0,
                                    make_layout((KP // 64, DN_BIG, 2)),
                                    offset=et_n * (KP // 32) * DN_BIG,
                                    data_format="nd",
                                )
                                .permute(0, 2, 1)
                                .flatten(0, 1)
                            )
                            mem_copy(sw_l1.next_write(), sw_n, options=copy_options(l2_cache_ctl=4))
                else:
                    for idx in range(n_tot):
                        u = c_in_span + idx * 4
                        desc = dt.int64(scalar.load_bypass(meta_gm.ptr(1 + u)))
                        expert = desc & 0x3FF
                        et = expert * 16 + col_big
                        mem_copy(
                            from_tensor(w_l1.next_write(), dt.uint8, make_layout((DN_TILE_BYTES,)), data_format="nd"),
                            from_tensor(w2, dt.uint8, make_layout((DN_TILE_BYTES,)), offset=et * DN_TILE_BYTES),
                            options=copy_options(l2_cache_ctl=4),
                        )
                        sw_src = (
                            from_tensor(
                                s2,
                                dt.float8_e8m0,
                                make_layout((KP // 64, DN_BIG, 2)),
                                offset=et * (KP // 32) * DN_BIG,
                                data_format="nd",
                            )
                            .permute(0, 2, 1)
                            .flatten(0, 1)
                        )
                        mem_copy(sw_l1.next_write(), sw_src, options=copy_options(l2_cache_ctl=4))
                        w_cur = w_l1.next_read()
                        sw_cur = sw_l1.next_read()
                        ax_r = from_tensor(ax_fp8, dt.fp4x2_e2m1, make_layout((16, KP)))
                        mem_copy(
                            ax_r,
                            tile_slice(a_l1_dn, (16, KP), (idx, 0)),
                            options=copy_options(mx_scale=tile_slice(sa_l1, (16, KP // 32), (idx, 0))),
                        )
                        for s in range(2):
                            mem_copy(
                                bx_fp4.next_write(),
                                tile_slice(w_cur, (DN_SUB, KP), (s, 0)),
                                options=copy_options(mx_scale=tile_slice(sw_cur, (KP // 32, DN_SUB), (0, s))),
                            )
                            matmul(acc_c.next_write(), ax_r, bx_fp4.next_read(), init=True, mx_mode=True, unit_flag=3)
                            mem_copy(ep_ub.next_write(), acc_c.next_read(), options=copy_options(unit_flag=3))
                cube_pipe_barrier(PIPE.ALL)
        else:
            down_w0 = BlockSync(
                "all_vec_to_vec",
                flag_id=sync_contract.FP4_DOWN_READY if n1_full_ep else sync_contract.STANDALONE_FP4_DOWN_W0_READY,
            )
            if lane == 0:
                ctrl2 = get_ctrl()
                set_ctrl(ctrl2 & ~((1 << 60) | (1 << 48)))
                acc_ub = Buffer(MemLoc.UB, dt.float32, make_layout((t_dim, 320)))
                out_ub = Buffer(MemLoc.UB, dt.bfloat16, make_layout((t_dim, 320)))
                acc_f = acc_ub.reshape(t_dim * 320)
                out_f = out_ub.reshape(t_dim * 320)
                meta_ub = Buffer(MemLoc.UB, dt.int32, make_layout((DEDUP_META_I32,)))
                mem_copy(meta_ub, meta_gm[:DEDUP_META_I32])
                vec_pipe_barrier(PIPE.ALL)
                num_u = dt.int64(meta_ub[0])
                for job in range(core, 2 * TRACK_OWNERS, resident_aic):
                    c_in_span = job % 4
                    with vf(mode="simd"):
                        m64 = reg.full_mask()
                        z0 = reg.vdups(dt.float32(0.0), dtype=dt.float32)
                        for k in d.range(t_dim * 5, unroll=5):
                            reg.vstore(acc_f, k * 64, z0, m64)
                        reg.vmem_bar(mode="vst_vld")
                    u_start = c_in_span
                    for u in range(u_start, num_u, 4):
                        desc = dt.int64(meta_ub[1 + u])
                        begin = (desc >> 16) & 0x3F
                        cnt = (desc >> 22) & 0x3F
                        for s in range(2):
                            ep = ep_ub.next_read()
                            ep_f = ep.reshape(16 * DN_SUB)
                            r_cur = dt.int64(0)
                            for lr in range(cnt):
                                tok = dt.int64(meta_ub[80 + begin + lr]) & 7
                                s_r = dt.int64(4)
                                if cnt == 5:
                                    s_r = dt.int64(4) if lr == 0 else dt.int64(3)
                                elif cnt >= 6:
                                    s_r = dt.int64(3) if lr < 4 else dt.int64(2)
                                dst0 = tok * 320 + s * 160
                                rbase = r_cur * DN_SUB
                                if s_r == 4:
                                    with vf(mode="simd"):
                                        m64 = reg.full_mask()
                                        m32 = reg.create_mask("vl32", elem_bits=32)
                                        for c_off in d.range(0, 128, 64, unroll=2):
                                            s01 = reg.vadd(
                                                reg.vload(ep_f, rbase + c_off),
                                                reg.vload(ep_f, rbase + c_off + DN_SUB),
                                                mask=m64,
                                            )
                                            s23 = reg.vadd(
                                                reg.vload(ep_f, rbase + c_off + 2 * DN_SUB),
                                                reg.vload(ep_f, rbase + c_off + 3 * DN_SUB),
                                                mask=m64,
                                            )
                                            reg.vstore(
                                                acc_f,
                                                dst0 + c_off,
                                                reg.vadd(
                                                    reg.vload(acc_f, dst0 + c_off),
                                                    reg.vadd(s01, s23, mask=m64),
                                                    mask=m64,
                                                ),
                                                m64,
                                            )
                                        t01 = reg.vadd(
                                            reg.vload(ep_f, rbase + 128),
                                            reg.vload(ep_f, rbase + 128 + DN_SUB),
                                            mask=m32,
                                        )
                                        t23 = reg.vadd(
                                            reg.vload(ep_f, rbase + 128 + 2 * DN_SUB),
                                            reg.vload(ep_f, rbase + 128 + 3 * DN_SUB),
                                            mask=m32,
                                        )
                                        reg.vstore(
                                            acc_f,
                                            dst0 + 128,
                                            reg.vadd(
                                                reg.vload(acc_f, dst0 + 128), reg.vadd(t01, t23, mask=m32), mask=m32
                                            ),
                                            m32,
                                        )
                                        reg.vmem_bar(mode="vst_vld")
                                elif s_r == 3:
                                    with vf(mode="simd"):
                                        m64 = reg.full_mask()
                                        m32 = reg.create_mask("vl32", elem_bits=32)
                                        for c_off in d.range(0, 128, 64, unroll=2):
                                            sm = reg.vadd(
                                                reg.vadd(
                                                    reg.vload(ep_f, rbase + c_off),
                                                    reg.vload(ep_f, rbase + c_off + DN_SUB),
                                                    mask=m64,
                                                ),
                                                reg.vload(ep_f, rbase + c_off + 2 * DN_SUB),
                                                mask=m64,
                                            )
                                            reg.vstore(
                                                acc_f,
                                                dst0 + c_off,
                                                reg.vadd(reg.vload(acc_f, dst0 + c_off), sm, mask=m64),
                                                m64,
                                            )
                                        tm = reg.vadd(
                                            reg.vadd(
                                                reg.vload(ep_f, rbase + 128),
                                                reg.vload(ep_f, rbase + 128 + DN_SUB),
                                                mask=m32,
                                            ),
                                            reg.vload(ep_f, rbase + 128 + 2 * DN_SUB),
                                            mask=m32,
                                        )
                                        reg.vstore(
                                            acc_f,
                                            dst0 + 128,
                                            reg.vadd(reg.vload(acc_f, dst0 + 128), tm, mask=m32),
                                            m32,
                                        )
                                        reg.vmem_bar(mode="vst_vld")
                                else:
                                    with vf(mode="simd"):
                                        m64 = reg.full_mask()
                                        m32 = reg.create_mask("vl32", elem_bits=32)
                                        for c_off in d.range(0, 128, 64, unroll=2):
                                            sm = reg.vadd(
                                                reg.vload(ep_f, rbase + c_off),
                                                reg.vload(ep_f, rbase + c_off + DN_SUB),
                                                mask=m64,
                                            )
                                            reg.vstore(
                                                acc_f,
                                                dst0 + c_off,
                                                reg.vadd(reg.vload(acc_f, dst0 + c_off), sm, mask=m64),
                                                m64,
                                            )
                                        tm = reg.vadd(
                                            reg.vload(ep_f, rbase + 128),
                                            reg.vload(ep_f, rbase + 128 + DN_SUB),
                                            mask=m32,
                                        )
                                        reg.vstore(
                                            acc_f,
                                            dst0 + 128,
                                            reg.vadd(reg.vload(acc_f, dst0 + 128), tm, mask=m32),
                                            m32,
                                        )
                                        reg.vmem_bar(mode="vst_vld")
                                r_cur = r_cur + s_r
                    with vf(mode="simd"):
                        m64 = reg.full_mask()
                        for k in d.range(t_dim * 5, unroll=5):
                            reg.vstore_pack(
                                out_f,
                                k * 64,
                                reg.vcast(reg.vload(acc_f, k * 64), dt.bfloat16, mask=m64, rounding=RoundingMode.RN),
                                m64,
                                pack_mode=reg.PackMode.B32_TO_B16,
                            )
                        reg.vmem_bar(mode="vst_vld")
                    vec_pipe_barrier(PIPE.ALL)
                    col_off = (job // 4) * 320
                    mem_copy(part24[c_in_span * t_dim : (c_in_span + 1) * t_dim, col_off : col_off + 320], out_ub)
                    if d.const_expr(wave0_push):
                        # Exactly one signal per resident worker, after its
                        # last first-half store. Surplus workers on 36/72
                        # can signal after their sole second-half store.
                        if job >= release_begin and job < release_begin + resident_aic:
                            down_w0.arrive(PIPE.MTE3)
                if d.const_expr(wave0_push):
                    down_w0.wait(PIPE.S)
                set_ctrl(ctrl2)
            else:
                if d.const_expr(wave0_push):
                    P40_W = 128
                    p40_elems = t_dim * P40_W
                    p40_bytes = p40_elems * 2
                    region_bytes = t_dim * H * 2
                    peers = Buffer(MemLoc.UB, dt.uint64, make_layout((WORLD_SIZE,)))
                    epoch = scalar.load_bypass(
                        from_tensor(window, dt.uint64, make_layout((1,)), offset=EPOCH_OFFSET).ptr(0)
                    )
                    slot = dt.int64(epoch) & (NUM_SLOTS - 1)
                    if core < push_lanes:
                        mem_copy(
                            from_tensor(peers, dt.uint32, make_layout((2 * WORLD_SIZE,))),
                            from_tensor(window, dt.uint32, make_layout((2 * WORLD_SIZE,)), offset=PEER_TABLE_OFFSET),
                        )
                    down_w0.arrive(PIPE.MTE3)
                    down_w0.wait(PIPE.S)
                    if core < push_lanes:
                        ctrl1_w0 = get_ctrl()
                        set_ctrl(ctrl1_w0 & ~((1 << 60) | (1 << 48)))
                        c_off = core * P40_W
                        slice_off = core * p40_bytes
                        p24_ub = Buffer(MemLoc.UB, dt.bfloat16, make_layout((4 * t_dim, P40_W)))
                        s_ub = Buffer(MemLoc.UB, dt.bfloat16, make_layout((t_dim, P40_W)))
                        packed = Buffer(MemLoc.UB, dt.uint8, make_layout((p40_bytes,)))
                        buf = from_tensor(packed, dt.bfloat16, make_layout((p40_elems,)), offset=0)
                        mem_copy(p24_ub, part24[0 : 4 * t_dim, c_off : c_off + P40_W])
                        mem_copy(s_ub, shared[0:t_dim, c_off : c_off + P40_W])
                        vec_pipe_barrier(PIPE.ALL)
                        p24_f = p24_ub.reshape(4 * t_dim * P40_W)
                        s_f = s_ub.reshape(p40_elems)
                        with vf(mode="simd"):
                            fm = reg.full_mask()
                            for tk_i in d.range(t_dim, unroll=t_dim):
                                t_s = tk_i * P40_W
                                a_lo = reg.vcast(
                                    reg.vload_unpack(s_f, t_s + 0, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                    dt.float32,
                                    mask=fm,
                                )
                                a_hi = reg.vcast(
                                    reg.vload_unpack(s_f, t_s + 64, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                    dt.float32,
                                    mask=fm,
                                )
                                for cp in d.range(4, unroll=4):
                                    po = (cp * t_dim + tk_i) * P40_W
                                    a_lo = reg.vadd(
                                        a_lo,
                                        reg.vcast(
                                            reg.vload_unpack(p24_f, po + 0, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                            dt.float32,
                                            mask=fm,
                                        ),
                                        mask=fm,
                                    )
                                    a_hi = reg.vadd(
                                        a_hi,
                                        reg.vcast(
                                            reg.vload_unpack(p24_f, po + 64, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                            dt.float32,
                                            mask=fm,
                                        ),
                                        mask=fm,
                                    )
                                reg.vstore_pack(
                                    buf,
                                    t_s + 0,
                                    reg.vcast(a_lo, dt.bfloat16, mask=fm, rounding=RoundingMode.RN),
                                    fm,
                                    pack_mode=reg.PackMode.B32_TO_B16,
                                )
                                reg.vstore_pack(
                                    buf,
                                    t_s + 64,
                                    reg.vcast(a_hi, dt.bfloat16, mask=fm, rounding=RoundingMode.RN),
                                    fm,
                                    pack_mode=reg.PackMode.B32_TO_B16,
                                )
                            reg.vmem_bar(mode="vst_vld")
                        vec_pipe_barrier(PIPE.ALL)
                        rnk = dt.int64(rank_id)
                        dst_off = DATA_OFFSET + slot * SLOT_BYTES + rnk * region_bytes + slice_off
                        for step in d.range_constexpr(1, WORLD_SIZE):
                            dst_r = rnk ^ step
                            dst_addr = dt.int64(peers[dst_r]) + dst_off
                            mem_copy(
                                make_tensor(make_pointer(dt.bfloat16, dst_addr, MemLoc.GM), make_layout((p40_elems,))),
                                buf,
                                options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP),
                            )
                        mem_copy(from_tensor(window, dt.bfloat16, make_layout((p40_elems,)), offset=dst_off), buf)
                        vec_pipe_barrier(PIPE.MTE3)
                        set_ctrl(ctrl1_w0)

    @jit
    def fp4_moe_body(
        ids,
        x_mx8,
        sx_mx8,
        x_fp4,
        sx_fp4,
        w13,
        s13,
        gu4,
        q4,
        sf4,
        w2,
        s2,
        part24,
        prob,
        a,
        sa,
        gu_s_part,
        q_s,
        sf_s,
        z,
        sz,
        shared,
        meta_gm,
        x_bf,
        gw,
        logits,
        text,
        visual,
        img,
        multiplier: dt.float32,
        gated: Constexpr[bool] = True,
        fast_gate: Constexpr[bool] = False,
        pre_gated: Constexpr[bool] = False,
        n1_full: Constexpr[bool] = False,
        window=None,
        rank_id=None,
        wave0_push: Constexpr[bool] = False,
    ):
        if d.const_expr(pre_gated):
            pass
        elif d.const_expr(gated):
            if is_aic():
                if d.const_expr(draft):
                    _gate_mm_dspark(x_bf, gw, logits)
                else:
                    _gate_mm_compact(x_bf, gw, logits, fast_gate)
                cube_pipe_barrier(PIPE.ALL)
            else:
                ctrl_g = get_ctrl()
                set_ctrl(ctrl_g & ~((1 << 60) | (1 << 48)))
                if d.const_expr(draft):
                    decompose_x_bf(x_bf, x_fp4, sx_fp4, aiv_base=5)
                    _quant_dense_floor_25(x_bf, x_mx8, sx_mx8, aiv_base=30)
                else:
                    decompose_x_bf(x_bf, x_fp4, sx_fp4, aiv_base=6)
                set_ctrl(ctrl_g)
                vec_pipe_barrier(PIPE.MTE3)
                if d.const_expr(draft or use_early_al1):
                    BlockSync("all_vec_to_cube", flag_id=sync_contract.STANDALONE_FP4_ACTIVATION_READY).arrive(
                        PIPE.MTE3
                    )
            tg = BlockSync("all_cube_to_vec", flag_id=sync_contract.FP4_GATE_LOGITS)
            tg.arrive(PIPE.FIXPIPE)
            onchip_rewind()
            _phase_sh_w13_24c(x_mx8, sx_mx8, a, sa, gu_s_part, wait_dq=draft)
            if d.const_expr(draft):
                _gate_topk_dspark(logits, text, visual, img, ids, prob, dt.float32(1.0))
            elif d.const_expr(fast_gate):
                gate_topk_fast(logits, text, visual, img, ids, prob, dt.float32(1.0))
            else:
                gate_topk(logits, text, visual, img, ids, prob, dt.float32(1.0))
            if is_aiv():
                meta_sync = BlockSync("all_vec_to_vec", flag_id=sync_contract.STANDALONE_FP4_META_READY)
                meta_sync.arrive(PIPE.MTE3)
                meta_sync.wait(PIPE.S)
                ctrl_m = get_ctrl()
                set_ctrl(ctrl_m & ~((1 << 60) | (1 << 48)))
                _build_fp4_dedup_meta(ids, prob, meta_gm)
                set_ctrl(ctrl_m)
                vec_pipe_barrier(PIPE.MTE3)
            sh13_done = BlockSync("all_cube_to_vec", flag_id=sync_contract.STANDALONE_FP4_SH13_READY)
            sh13_done.arrive(PIPE.FIXPIPE)
            fence = BlockSync("all_vec_to_cube", flag_id=sync_contract.STANDALONE_FP4_UP_READY)
            fence.arrive(PIPE.MTE3)
            if d.const_expr(not use_early_al1):
                fence.wait(PIPE.S)
            sh13_done.wait(PIPE.S)
            onchip_rewind()
        else:
            if is_aiv():
                ctrl_g = get_ctrl()
                set_ctrl(ctrl_g & ~((1 << 60) | (1 << 48)))
                decompose_x_bf(x_bf, x_fp4, sx_fp4)
                _build_fp4_dedup_meta(ids, prob, meta_gm, target_aiv=dedup_lane)
                set_ctrl(ctrl_g)
                vec_pipe_barrier(PIPE.MTE3)
            if d.const_expr(not routed_only):
                _phase_sh_w13_24c(x_mx8, sx_mx8, a, sa, gu_s_part)
                sh13_done = BlockSync("all_cube_to_vec", flag_id=sync_contract.STANDALONE_FP4_SH13_READY)
                sh13_done.arrive(PIPE.FIXPIPE)
            fence = BlockSync("all_vec_to_cube", flag_id=sync_contract.STANDALONE_FP4_UP_READY)
            fence.arrive(PIPE.MTE3)
            fence.wait(PIPE.S)
            if d.const_expr(not routed_only):
                sh13_done.wait(PIPE.S)
            onchip_rewind()

        sh_q_ready = BlockSync(
            "all_vec_to_cube",
            flag_id=sync_contract.FP4_SH_Q_READY if n1_full else sync_contract.STANDALONE_FP4_SH_Q_READY,
        )
        transfer9_a = BlockSync(
            "all_cube_to_vec", flag_id=sync_contract.FP4_T9A if n1_full else sync_contract.STANDALONE_FP4_T9A
        )
        transfer9_b = BlockSync(
            "all_cube_to_vec", flag_id=sync_contract.FP4_T9B if n1_full else sync_contract.STANDALONE_FP4_T9B
        )
        transfer10_a = BlockSync(
            "all_vec_to_cube", flag_id=sync_contract.FP4_T10A if n1_full else sync_contract.STANDALONE_FP4_T10A
        )
        transfer10_b = BlockSync(
            "all_vec_to_cube", flag_id=sync_contract.FP4_T10B if n1_full else sync_contract.STANDALONE_FP4_T10B
        )

        if d.const_expr(((gated and (not pre_gated)) or n1_full) and use_early_al1):
            if is_aic():
                BlockSync(
                    "all_vec_to_cube",
                    flag_id=sync_contract.W4A_X_FP4 if n1_full else sync_contract.STANDALONE_FP4_ACTIVATION_READY,
                ).wait(PIPE.MTE2)
        elif d.const_expr(n1_full):
            if is_aic():
                BlockSync("all_vec_to_cube", flag_id=sync_contract.W4A_X_FP4).wait(PIPE.MTE2)
                BlockSync("all_vec_to_cube", flag_id=sync_contract.W4A_META).wait(PIPE.S)
        _phase_up_fp4_dedup(
            meta_gm,
            x_fp4,
            sx_fp4,
            w13,
            s13,
            gu4,
            transfer9_a,
            transfer9_b,
            fence_in=BlockSync(
                "all_vec_to_cube",
                flag_id=sync_contract.FP4_UP_INPUT_READY,
            )
            if (((gated and (not pre_gated)) or n1_full) and use_early_al1)
            else None,
        )

        if is_aiv():
            core_v = dt.int64(get_block_idx())
            lane_v = dt.int64(get_subblock_id())
            # Only subblock 1 owns the SwiGLU scratch. Keep this test
            # distinct from the DOWN consumer's lane == 0 guard. On CANN
            # 9.3 identical predicates fuse across the on-chip rewind and
            # the routed-only program fails buffer lifetime verification.
            if lane_v != 1:
                # lane==0 owns ep_ub (L0C->UB) exclusively; consume t9a/t9b cleanly for infinite replay safety,
                # zero UB touched here -> enters DOWN immediately at UP Wave B end while lane==1 runs SwiGLU Wave B!
                if d.const_expr(not routed_only):
                    sh_q_ready.arrive(PIPE.MTE3)
                transfer9_a.wait(PIPE.S)
                transfer10_a.arrive(PIPE.MTE3)
                transfer9_b.wait(PIPE.S)
                transfer10_b.arrive(PIPE.MTE3)
            else:
                # lane==1 has a completely separate physical 256 KB UB -> ZERO collision with AIC L0C->UB ep_ub!
                ctrl = get_ctrl()
                set_ctrl(ctrl & ~((1 << 60) | (1 << 48)))
                if d.const_expr(not routed_only):
                    if core_v < t_dim:
                        p_ub_s = Buffer(MemLoc.UB, dt.float32, make_layout((4, N_UP)))
                        src_s = Buffer(MemLoc.UB, dt.bfloat16, make_layout((640,)))
                        dest_s = Buffer(MemLoc.UB, dt.float8_e4m3fn, make_layout((KP,)))
                        scale_s = Buffer(MemLoc.UB, dt.uint8, make_layout((32,)))
                        for ks in d.range(4):
                            mem_copy(
                                p_ub_s[ks : ks + 1, None],
                                gu_s_part[ks * t_dim + core_v : ks * t_dim + core_v + 1, None],
                            )
                        vec_pipe_barrier(PIPE.ALL)
                        p_f = p_ub_s.reshape(4 * N_UP)
                        with vf(mode="simd"):
                            m64 = reg.full_mask()
                            for k in d.range(9, unroll=9):
                                off = k * 64
                                s0 = reg.vadd(reg.vload(p_f, off), reg.vload(p_f, N_UP + off), mask=m64)
                                s1 = reg.vadd(reg.vload(p_f, 2 * N_UP + off), reg.vload(p_f, 3 * N_UP + off), mask=m64)
                                reg.vstore_pack(
                                    src_s,
                                    off,
                                    reg.vcast(
                                        reg.vadd(s0, s1, mask=m64), dt.bfloat16, mask=m64, rounding=RoundingMode.RN
                                    ),
                                    m64,
                                    pack_mode=reg.PackMode.B32_TO_B16,
                                )
                            reg.vmem_bar(mode="vst_vld")
                        activate(src_s, dest_s, scale_s, None, 1.0, 2 if draft else 0)
                        mem_copy(from_tensor(q_s, dt.float8_e4m3fn, make_layout((KP,)), offset=core_v * KP), dest_s)
                        mem_copy(
                            from_tensor(sf_s, dt.uint8, make_layout((KP // 32,)), offset=core_v * (KP // 32)),
                            scale_s[: KP // 32],
                        )
                        vec_pipe_barrier(PIPE.MTE3)
                    sh_q_ready.arrive(PIPE.MTE3)

                meta_ub = Buffer(MemLoc.UB, dt.int32, make_layout((DEDUP_META_I32,)))
                src_ub = Buffer(MemLoc.UB, dt.bfloat16, make_layout((S_VAL + 1, N_UP)))
                p_ub = Buffer(MemLoc.UB, dt.float32, make_layout((8,)))
                bf_tmp = Buffer(MemLoc.UB, dt.bfloat16, make_layout((384,)))
                q_tmp = Buffer(MemLoc.UB, dt.fp4x2_e2m1, make_layout((512,)))
                q_u32 = from_tensor(q_tmp, dt.uint32, make_layout((64,)))
                q_out = Buffer(MemLoc.UB, dt.uint8, make_layout((4, 192)))
                sf_out = Buffer(MemLoc.UB, dt.uint8, make_layout((4, 32)))
                q_out_f = q_out.reshape(4 * 192)
                sf_out_f = sf_out.reshape(4 * 32)

                transfer9_a.wait(PIPE.S)
                mem_copy(meta_ub, meta_gm[:DEDUP_META_I32])
                vec_pipe_barrier(PIPE.ALL)
                num_u_v = dt.int64(meta_ub[0])
                if d.const_expr(draft):
                    mid_u_v = dt.int64(5) if num_u_v >= 10 else (num_u_v >> 1)
                else:
                    if d.const_expr(use_midu_bal):
                        mid_u_v = (
                            dt.int64(16)
                            if num_u_v >= 28
                            else (
                                dt.int64(10)
                                if num_u_v >= 22
                                else (
                                    (((num_u_v * 6) // TRACK_OWNERS) * TRACK_OWNERS) // 6
                                    if num_u_v >= 11
                                    else (num_u_v >> 1)
                                )
                            )
                        )
                        if mid_u_v >= num_u_v:
                            mid_u_v = num_u_v >> 1
                    else:
                        mid_u_v = (
                            (((num_u_v * 6) // TRACK_OWNERS) * TRACK_OWNERS) // 6 if num_u_v >= 11 else (num_u_v >> 1)
                        )
                        if mid_u_v >= num_u_v:
                            mid_u_v = num_u_v >> 1

                for wv in range(2):
                    if wv == 1:
                        transfer9_b.wait(PIPE.S)
                    for r_idx in range(core_v, routes_n, resident_aic):
                        ut = dt.int64(meta_ub[80 + r_idx])
                        u_id = ut >> 3
                        in_wave = (u_id < mid_u_v) if wv == 0 else (u_id >= mid_u_v and u_id < num_u_v)
                        if in_wave:
                            orig_r = dt.int64(meta_ub[40 + r_idx])
                            tok_id = ut & 7
                            desc_u = dt.int64(meta_ub[1 + u_id])
                            begin_u = (desc_u >> 16) & 0x3F
                            cnt_u = (desc_u >> 22) & 0x3F
                            lr_u = r_idx - begin_u
                            s_r = dt.int64(4)
                            r_off = lr_u * 4
                            if cnt_u == 5:
                                s_r = dt.int64(4) if lr_u == 0 else dt.int64(3)
                                r_off = dt.int64(0) if lr_u == 0 else (1 + lr_u * 3)
                            elif cnt_u >= 6:
                                s_r = dt.int64(3) if lr_u < 4 else dt.int64(2)
                                r_off = (lr_u * 3) if lr_u < 4 else (4 + lr_u * 2)
                            g_row = (u_id * t_dim + tok_id) * S_VAL
                            mem_copy(src_ub[:S_VAL, None], gu4[g_row : g_row + S_VAL, None])
                            mem_copy(p_ub[:1], prob[orig_r : orig_r + 1])
                            vec_pipe_barrier(PIPE.ALL)
                            src_f = src_ub.reshape((S_VAL + 1) * N_UP)
                            if s_r == 4:
                                with vf(mode="simd"):
                                    m32 = reg.full_mask()
                                    first = reg.create_mask("vl32", elem_bits=32)
                                    zero = reg.vdups(dt.float32(0.0), dtype=dt.float32)
                                    weight = reg.vmuls(reg.vload_broadcast(p_ub, 0), multiplier, mask=m32)
                                    v0 = _eval_swiglu_vec(0, src_f, weight, zero, first, m32)
                                    v1 = _eval_swiglu_vec(1, src_f, weight, zero, first, m32)
                                    v2 = _eval_swiglu_vec(2, src_f, weight, zero, first, m32)
                                    v3 = _eval_swiglu_vec(3, src_f, weight, zero, first, m32)
                                    v4 = _eval_swiglu_vec(4, src_f, weight, zero, first, m32)
                                    _decomp_288_batched_fixed(
                                        v0, v1, v2, v3, v4, bf_tmp, q_tmp, q_u32, q_out_f, sf_out_f, 4
                                    )
                                    reg.vmem_bar(mode="vst_vld")
                            elif s_r == 3:
                                with vf(mode="simd"):
                                    m32 = reg.full_mask()
                                    first = reg.create_mask("vl32", elem_bits=32)
                                    zero = reg.vdups(dt.float32(0.0), dtype=dt.float32)
                                    weight = reg.vmuls(reg.vload_broadcast(p_ub, 0), multiplier, mask=m32)
                                    v0 = _eval_swiglu_vec(0, src_f, weight, zero, first, m32)
                                    v1 = _eval_swiglu_vec(1, src_f, weight, zero, first, m32)
                                    v2 = _eval_swiglu_vec(2, src_f, weight, zero, first, m32)
                                    v3 = _eval_swiglu_vec(3, src_f, weight, zero, first, m32)
                                    v4 = _eval_swiglu_vec(4, src_f, weight, zero, first, m32)
                                    _decomp_288_batched_fixed(
                                        v0, v1, v2, v3, v4, bf_tmp, q_tmp, q_u32, q_out_f, sf_out_f, 3
                                    )
                                    reg.vmem_bar(mode="vst_vld")
                            else:
                                with vf(mode="simd"):
                                    m32 = reg.full_mask()
                                    first = reg.create_mask("vl32", elem_bits=32)
                                    zero = reg.vdups(dt.float32(0.0), dtype=dt.float32)
                                    weight = reg.vmuls(reg.vload_broadcast(p_ub, 0), multiplier, mask=m32)
                                    v0 = _eval_swiglu_vec(0, src_f, weight, zero, first, m32)
                                    v1 = _eval_swiglu_vec(1, src_f, weight, zero, first, m32)
                                    v2 = _eval_swiglu_vec(2, src_f, weight, zero, first, m32)
                                    v3 = _eval_swiglu_vec(3, src_f, weight, zero, first, m32)
                                    v4 = _eval_swiglu_vec(4, src_f, weight, zero, first, m32)
                                    _decomp_288_batched_fixed(
                                        v0, v1, v2, v3, v4, bf_tmp, q_tmp, q_u32, q_out_f, sf_out_f, 2
                                    )
                                    reg.vmem_bar(mode="vst_vld")
                            vec_pipe_barrier(PIPE.ALL)
                            dst_row0 = u_id * 16 + r_off
                            for s in range(s_r):
                                mem_copy(
                                    from_tensor(
                                        q4, dt.uint8, make_layout((KP // 2,)), offset=(dst_row0 + s) * (KP // 2)
                                    ),
                                    from_tensor(q_out, dt.uint8, make_layout((KP // 2,)), offset=s * 192),
                                )
                            if s_r == 4:
                                mem_copy(
                                    from_tensor(sf4, dt.uint8, make_layout((128,)), offset=dst_row0 * 32),
                                    from_tensor(sf_out, dt.uint8, make_layout((128,)), offset=0),
                                )
                            elif s_r == 3:
                                mem_copy(
                                    from_tensor(sf4, dt.uint8, make_layout((96,)), offset=dst_row0 * 32),
                                    from_tensor(sf_out, dt.uint8, make_layout((96,)), offset=0),
                                )
                            else:
                                mem_copy(
                                    from_tensor(sf4, dt.uint8, make_layout((64,)), offset=dst_row0 * 32),
                                    from_tensor(sf_out, dt.uint8, make_layout((64,)), offset=0),
                                )
                    vec_pipe_barrier(PIPE.MTE3)
                    if wv == 0:
                        transfer10_a.arrive(PIPE.MTE3)
                    else:
                        transfer10_b.arrive(PIPE.MTE3)
                set_ctrl(ctrl)
        onchip_rewind()

        _phase_sh_w2_and_dn_fp4_dedup(
            q_s,
            sf_s,
            z,
            sz,
            shared,
            sh_q_ready,
            meta_gm,
            q4,
            sf4,
            w2,
            s2,
            part24,
            transfer10_a,
            transfer10_b,
            window=window,
            rank_id=rank_id,
            wave0_push=wave0_push,
            n1_full_ep=n1_full,
        )

    if prefill:
        return decompose_x_bf, _eval_swiglu_vec, _decomp_288_batched_fixed
    return fp4_moe_body


def build_fp4_moe_stage(spec: "FusedLayerSpec", *, grid: CoreGrid = TRACK_F_GRID):
    """Return the native FP4 UP, SwiGLU, DOWN and shared-expert stage."""
    return build_fp4_moe_body(spec.fp4_moe, draft=spec.num_tokens == 5, grid=grid)
