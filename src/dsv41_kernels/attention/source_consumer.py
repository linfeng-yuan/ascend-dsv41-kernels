# SPDX-License-Identifier: Apache-2.0
"""C1/C2 index publication and native source-consumer kernels."""

import functools

import torch
import triton
import triton.language as tl

from .._internal.core_grid import TRACK_F_GRID, stream_grid
from .._internal.sync_contract import (
    STANDALONE_CONSUMER_GM_BRIDGE_CONSUMED,
    STANDALONE_CONSUMER_GM_BRIDGE_PRODUCED,
    STANDALONE_CONSUMER_SCORE_READY,
)
from .qsli_decode import _finish_qsli, _publish_qsli_plan, can_decode_qsli


@triton.jit
def _publish_full_index(
    selected,
    pos,
    blocks,
    counts,
    cu,
    used,
    out,
    lengths,
    live_blocks,
    live_counts,
    plan,
    ROWS: tl.constexpr,
    SHORT: tl.constexpr,
):
    # Existing QSLI plan generation reads counts only when used > 2048.
    # It never depends on values written concurrently by other programs.
    block = tl.program_id(0)
    start: tl.constexpr = 14 if ROWS == 6 else 7
    if block < start:
        if ROWS == 6:
            _publish_qsli_plan(selected, pos, counts, cu, used, out, lengths, plan)
        else:
            _finish_qsli(selected, pos, cu, used, out, lengths, 1)
    elif block == start:
        idx = tl.arange(0, 8)
        mask = idx < ROWS
        if SHORT:
            length = tl.load(used)
            live = tl.load(cu + 1)
            if (length <= 512) & (live == ROWS):
                visible = tl.maximum(length - live + idx + 1, 0)
                # Mirror the skipped CANN output. Later partial replays
                # leave the inactive rows of this private scratch untouched.
                tl.store(counts + idx, (visible + 7) // 8, mask=mask)
                tl.store(live_counts + idx, (visible + 7) // 8, mask=mask)
                return
        vals = tl.load(counts + idx, mask=mask, other=0)
        tl.store(live_counts + idx, vals, mask=mask)
    else:
        # Up to 512 visible tokens, each row has at most 64 candidate
        # blocks. All of them are selected in chronological block order.
        worker = block - start - 1
        off = tl.arange(0, 512)
        dst = worker * 512 + off
        if SHORT:
            length = tl.load(used)
            live = tl.load(cu + 1)
            if (length <= 512) & (live == ROWS):
                row = worker // 4
                visible = tl.maximum(length - live + row + 1, 0)
                candidate = worker % 4 * 512 + off
                values = tl.where(candidate * 8 < visible, candidate, -1)
                tl.store(blocks + dst, values)
                tl.store(live_blocks + dst, values)
                return
        tl.store(live_blocks + dst, tl.load(blocks + dst))


def _publishable(q, common, dst, counts, positions, out, lengths):
    m = q.shape[0]
    cu, used = common["cu_seqlens_q"], common["seqused_k"]
    return (
        m in (6, 7)
        and q.shape == (m, 32, 64)
        and q.dtype == torch.uint8
        and all(
            x is not None and x.is_contiguous() and x.dtype == torch.int32 and x.device == q.device
            for x in (dst, counts, out, lengths)
        )
        and dst.shape == (m, 1, 2048)
        and counts.shape == lengths.shape == (m, 1)
        and out.shape == (m, 512)
        and positions.shape == (m,)
        and positions.is_contiguous()
        and cu.shape == (2,)
        and cu.is_contiguous()
        and used.numel() == 1
        and cu.dtype == used.dtype == torch.int32
        and (m == 7 or can_decode_qsli(q, common, dst, counts, positions, out, lengths))
    )


def publish_full_index(indices, positions, blocks, counts, common, out, lengths, dst, dst_counts, *, short):
    rows = indices.shape[0]
    plan = torch.empty(1024, dtype=torch.int32, device=indices.device) if rows == 6 else None
    programs = (14 if rows == 6 else 7) + 1 + rows * 4
    _publish_full_index[(programs,)](
        indices,
        positions,
        blocks,
        counts,
        common["cu_seqlens_q"],
        common["seqused_k"],
        out,
        lengths,
        dst,
        dst_counts,
        plan,
        rows,
        short,
    )
    return plan


@functools.cache
def _write_short_indices_body():
    import cannbotdsl as d
    from cannbotdsl import Buffer, MemLoc, make_layout, mem_copy
    from cannbotdsl import dtypes as dt
    from cannbotdsl.lang.vf import vf
    from cannbotdsl.ops import reg

    @d.jit
    def write(rows, used, pos, cu, out, lens):
        size = used[0]
        row = d.get_block_idx() * 2 + d.get_subblock_id()
        if row < rows:
            live = cu[1]
            limit = dt.int32(0)
            if row < live:
                limit = max(dt.int32(0), min(dt.int32(pos[row]) + 1, size - live + dt.int32(row) + 1))
            output = Buffer(MemLoc.UB, dt.int32, make_layout((1, 512)))
            total = Buffer(MemLoc.UB, dt.int32, make_layout((8,)))
            with vf(mode="simd"):
                fm = reg.full_mask()
                for i in range(8):
                    col = reg.varange(i * 64, dt.int32)
                    reg.vstore(
                        output,
                        i * 64,
                        reg.vselect(col, reg.vdups(-1, dt.int32, mask=fm), cond_mask=reg.vlts(col, limit, mask=fm)),
                        fm,
                    )
                reg.vstore_first(total, 0, reg.vdups(limit, dt.int32, mask=fm))
                reg.vmem_bar("vst_vld")
            mem_copy(out[row : row + 1, 0:512], output)
            mem_copy(lens[row : row + 1,], total[0:1,])

    return write


@functools.cache
def build_source_consumer_short_stage(
    pages: int,
    pitch: int,
    capacity: int,
    pdtype: torch.dtype,
    stride: int,
    score_ring_depth: int = 4,
):
    """Build a fused six-row C1 consumer with a host-proven used <= 512.

    QKV projection writes Q and SWA in place. The four index tensors are
    request positions, CU, used length, and the caller's TopK output; no
    score ring or key cache is read by the short device stage.
    """
    import cannbotdsl as d
    from cannbotdsl import Tensor
    from cannbotdsl import dtypes as dt

    if min(pages, pitch, capacity) <= 0 or pdtype not in (torch.int32, torch.int64):
        raise ValueError("Invalid C1 short consumer layout")
    if stride not in (6, 32) or score_ring_depth not in (2, 4):
        raise ValueError("Invalid C1 short consumer specialization")
    from .qkv_prelude import compile_qkv_prelude

    project, projection_specs = compile_qkv_prelude(6, stride, False, body_only=True)
    write_short_indices = _write_short_indices_body()

    @d.jit
    def short(
        x_fp8: Tensor,
        x_sf: Tensor,
        w_qkv_nz: Tensor,
        ws_qkv_32: Tensor,
        q_gamma: Tensor,
        kv_gamma: Tensor,
        w_qb_nz: Tensor,
        ws_qb: Tensor,
        cos: Tensor,
        sin: Tensor,
        slots: Tensor,
        cache: Tensor,
        comb_scr: Tensor,
        q_scale_pad: Tensor,
        q_quant: Tensor,
        q_scale: Tensor,
        q_norm: Tensor,
        q_out: Tensor,
        gap_u32: dt.int64,
        q_eps: dt.float32,
        kv_eps: dt.float32,
        pos: Tensor,
        cu: Tensor,
        used: Tensor,
        out: Tensor,
        lengths: Tensor,
    ):
        project(
            x_fp8,
            x_sf,
            w_qkv_nz,
            ws_qkv_32,
            q_gamma,
            kv_gamma,
            w_qb_nz,
            ws_qb,
            cos,
            sin,
            slots,
            cache,
            comb_scr,
            q_scale_pad,
            q_quant,
            q_scale,
            q_norm,
            q_out,
            gap_u32,
            q_eps,
            kv_eps,
        )
        write_short_indices(6, used, pos, cu, out, lengths)

    S = d.TensorSpec
    return short, (
        *projection_specs,
        S((6,), dt.int64 if pdtype == torch.int64 else dt.int32),
        S((2,), dt.int32),
        S((1,), dt.int32),
        S((6, 512), dt.int32),
        S((6,), dt.int32),
    )


@functools.lru_cache(16)
def compile_source_consumer(
    rows,
    pages,
    pitch,
    cap,
    pdtype,
    ratio=1,
    prefix_stride=None,
    *,
    body_only=False,
    score_ring_depth=2,
    grid=TRACK_F_GRID,
    gm_bridge=False,
):
    """Keep stock MXFP4 dot and ordered BF16 accumulation. Fuse only candidate selection."""
    if not body_only and rows == 6 and ratio == 1 and pdtype == torch.int64 and prefix_stride in (6, 32) and score_ring_depth == 4:
        from .._internal import ascendc

        aot = ascendc.program(f"src_consumer_c1_s{prefix_stride}", grid)
        if aot is not None:
            return aot
    import cannbotdsl as d
    from cannbotdsl import (
        Buffer,
        MemLoc,
        RingBuffer,
        Tensor,
        copy_options,
        from_tensor,
        host,
        kernel,
        make_layout,
        mem_copy,
    )
    from cannbotdsl import (
        dtypes as dt,
    )
    from cannbotdsl.lang.vf import vf
    from cannbotdsl.ops import reg
    from cannbotdsl import is_aic, is_aiv
    from cannbotdsl.ops.sync import (
        PIPE,
        cube_sync_block_arrive,
        cube_sync_block_wait,
        global_sync_all,
        vec_pipe_barrier,
        vec_sync_block_arrive,
        vec_sync_block_wait,
    )
    from cannbotdsl.tensor import tile_slice

    if (body_only or prefix_stride is not None) and grid != TRACK_F_GRID:
        raise ValueError("Fused R21 consumer requires the 32/64 owner layout")
    blocks = grid.num_aic
    ntiles = blocks // ((rows + 1) // 2)

    # Radix threshold in transformed BF16 order. Ties keep the L20 candidate order.
    @d.jit
    def _rank(keys: Tensor, length, tmp: Tensor):
        with vf(mode="simd"):
            m = reg.full_mask(elem_bits=16)
            all8 = reg.full_mask(elem_bits=8)
            zero = reg.vdups(0, dt.uint16, mask=m)
            full = reg.vdups(65535, dt.uint16, mask=m)
            high = zero
            threshold = zero
            for digit in d.range_constexpr(2):
                c0 = zero
                c1 = zero
                for i in range(length // 256):
                    x = reg.vload(keys, i * 256)
                    y = reg.vload(keys, i * 256 + 128)
                    if d.const_expr(digit == 1):
                        xh = reg.vshr(x, 8, mask=m)
                        yh = reg.vshr(y, 8, mask=m)
                        x = reg.vselect(zero, x, cond_mask=reg.vlt(xh, high, mask=m))
                        y = reg.vselect(zero, y, cond_mask=reg.vlt(yh, high, mask=m))
                        x = reg.vselect(full, x, cond_mask=reg.vgt(xh, high, mask=m))
                        y = reg.vselect(full, y, cond_mask=reg.vgt(yh, high, mask=m))
                    low, hi = reg.vdeinterleave(
                        reg.vreinterpret_lanes(x, dt.uint8), reg.vreinterpret_lanes(y, dt.uint8)
                    )
                    if d.const_expr(digit == 0):
                        vals = hi
                    else:
                        vals = low
                    c0 = reg.vhistogram_accumulate(c0, vals, mask=all8, bin=0)
                    c1 = reg.vhistogram_accumulate(c1, vals, mask=all8, bin=1)
                need = reg.vdups(length - 511, dt.uint16, mask=m)
                lo = reg.vselect(reg.varange(0, dt.uint16), full, cond_mask=reg.vge(c0, need, mask=m))
                hi = reg.vselect(reg.varange(128, dt.uint16), full, cond_mask=reg.vge(c1, need, mask=m))
                chosen = reg.vdup(reg.vreduce_min(reg.vmin(lo, hi, mask=m), mask=m), mask=m)
                if d.const_expr(digit == 0):
                    high = chosen
                else:
                    threshold = reg.vadd(reg.vshl(high, 8, mask=m), chosen, mask=m)
            u = reg.vsqueeze_and_storeunalign_init(tmp)
            for i in range(length // 128):
                reg.vsqueeze_and_storeunalign(
                    tmp,
                    0,
                    reg.varange(i * 128, dt.uint16),
                    u,
                    mask=reg.vgt(reg.vload(keys, i * 128), threshold, mask=m),
                )
            for i in range(length // 128):
                reg.vsqueeze_and_storeunalign(
                    tmp,
                    0,
                    reg.varange(i * 128, dt.uint16),
                    u,
                    mask=reg.veq(reg.vload(keys, i * 128), threshold, mask=m),
                )
            reg.vsqueeze_and_storeunalign_finalize(tmp, 0, u)
            reg.vmem_bar("vst_vld")

    # Keep the separate launch for all other call sites.
    decorate = d.jit if prefix_stride is not None or body_only else kernel

    @decorate
    def _reindex(
        q: Tensor,
        qs: Tensor,
        w: Tensor,
        k: Tensor,
        ks: Tensor,
        table: Tensor,
        pos: Tensor,
        cu: Tensor,
        used: Tensor,
        cand: Tensor,
        length: Tensor,
        scores: Tensor,
        out: Tensor,
        lens: Tensor,
        gather: Tensor = None,
        qk_gm: Tensor = None,
    ):
        block = d.get_block_idx()
        sub = d.get_subblock_id()
        size = used[0]
        live = cu[1]
        # The producer exposes all visible positions when the whole prefix fits.
        if size > 512:
            if d.const_expr(ratio == 1) and size > 32768:
                if is_aiv():
                    aiv_id = block * 2 + sub
                    ku = Buffer(MemLoc.UB, dt.uint8, make_layout((16, 512)))
                    ksu = Buffer(MemLoc.UB, dt.uint8, make_layout((16, 32)))
                    ku_flat = from_tensor(ku, dt.uint8, make_layout((1, 8192)))
                    ksu_flat = from_tensor(ksu, dt.uint8, make_layout((1, 512)))
                    for t in d.range(aiv_id, rows * 128, blocks * 2, unroll=1):
                        r_g = t // 128
                        ct_g = t % 128
                        if r_g < live:
                            cnt_g = length[r_g, 0]
                            nt_g = (cnt_g + 15) // 16
                            if ct_g < nt_g:
                                last_g = max(dt.int32(0), cnt_g - dt.int32(1))
                                for bi in d.range(16):
                                    bid = max(dt.int32(0), cand[r_g, min(ct_g * 16 + bi, last_g)])
                                    pg = bid >> 4
                                    sb = bid & 15
                                    phys = table[0, pg]
                                    k_off = dt.int64(phys) * dt.int64(k.stride[0]) + dt.int64(sb) * dt.int64(512)
                                    ks_off = dt.int64(phys) * dt.int64(ks.stride[0]) + dt.int64(sb) * dt.int64(32)
                                    mem_copy(ku[bi : bi + 1, 0:512], from_tensor(k, dt.uint8, make_layout((1, 512)), offset=k_off))
                                    mem_copy(ksu[bi : bi + 1, 0:32], from_tensor(ks, dt.uint8, make_layout((1, 32)), offset=ks_off))
                                vec_pipe_barrier(PIPE.ALL)
                                mem_copy(gather[t : t + 1, 0:8192], ku_flat)
                                mem_copy(gather[t : t + 1, 8192:8704], ksu_flat)
                global_sync_all()
            ql = Buffer(MemLoc.L1, dt.fp4x2_e2m1, make_layout((64, 128)), data_format="nz")
            kl = RingBuffer(MemLoc.L1, dt.fp4x2_e2m1, make_layout((128, 128)), depth=score_ring_depth, data_format="nz")
            qsl = Buffer(MemLoc.L1, dt.float8_e8m0, make_layout((4, 64)), data_format="nz")
            ksl = RingBuffer(MemLoc.L1, dt.float8_e8m0, make_layout((4, 128)), depth=score_ring_depth, data_format="nz")
            a = Buffer(MemLoc.L0A, dt.fp4x2_e2m1, make_layout((64, 128)))
            b = RingBuffer(MemLoc.L0B, dt.fp4x2_e2m1, make_layout((128, 128)), depth=score_ring_depth, data_format="nz")
            c = RingBuffer(MemLoc.L0C, dt.float32, make_layout((64, 128)), depth=score_ring_depth)
            bridge = (
                Buffer(MemLoc.UB, dt.bfloat16, make_layout((32, 128)))
                if d.const_expr(gm_bridge)
                else RingBuffer(MemLoc.UB, dt.bfloat16, make_layout((32, 128)), depth=score_ring_depth)
            )
            head = Buffer(MemLoc.UB, dt.float32, make_layout((1, 32)))
            weights = Buffer(MemLoc.UB, dt.bfloat16, make_layout((1, 32)))
            result = RingBuffer(MemLoc.UB, dt.uint16, make_layout((1, 128)), depth=score_ring_depth)
            if d.const_expr(ratio == 1) and size > 32768:
                per_row = blocks // rows
                r = block // per_row
                part = block % per_row
                if block < per_row * rows and r < live:
                    count_r = length[r, 0]
                    n_tiles_r = (count_r + 15) // 16
                    first = min(r, rows - 2)
                    which_sub = r - first
                    mem_copy(
                        from_tensor(ql, dt.uint8, make_layout((64, 64)), data_format="nz"),
                        q[first * 32 : first * 32 + 64, 0:64],
                    )
                    mem_copy(qsl.permute(1, 0), qs[first * 32 : first * 32 + 64, 0:4].view(dtype=dt.float8_e8m0))
                    mem_copy(a, ql, options=copy_options(mx_scale=qsl.permute(1, 0)))
                    mem_copy(head, w[r : r + 1, 0:32])
                    with vf(mode="simd"):
                        fm = reg.update_mask(32)[0]
                        t = reg.vcast(reg.vload(head, 0), dt.bfloat16, mask=fm, reg_layout=reg.RegLayout.ZERO)
                        packed = reg.vpack(reg.vreinterpret_lanes(t, dt.uint32), dt.uint16, part="lower")
                        reg.vstore(weights, 0, reg.vreinterpret(packed, dt.bfloat16), reg.update_mask(32, elem_bits=16)[0])
                        reg.vmem_bar("vst_vld")
                    for ct in d.range(part, n_tiles_r, per_row, unroll=1):
                        g_off = dt.int64(r * 128 + ct) * dt.int64(8704)
                        kt = from_tensor(gather, dt.fp4x2_e2m1, make_layout((128, 128)), offset=g_off)
                        st = from_tensor(gather, dt.float8_e8m0, make_layout((128, 4)), offset=g_off + dt.int64(8192))
                        mem_copy(kl.next_write(), kt)
                        mem_copy(ksl.next_write(), st.permute(1, 0))
                        mem_copy(b.next_write(), kl.next_read(), options=copy_options(mx_scale=ksl.next_read()))
                        acc = c.next_write()
                        d.matmul(acc, a, b.next_read(), init=True, mx_mode=True)
                        y = c.next_read()
                        if d.const_expr(gm_bridge):
                            step_idx = (ct - part) // per_row
                            gm_slot = step_idx & 1
                            if is_aic():
                                if step_idx >= 2:
                                    cube_sync_block_wait(PIPE.S, STANDALONE_CONSUMER_GM_BRIDGE_CONSUMED, mode=2)
                                mem_copy(qk_gm[gm_slot : gm_slot + 1, block : block + 1, 0:64, 0:128].reshape(64, 128), y)
                                cube_sync_block_arrive(PIPE.FIXPIPE, STANDALONE_CONSUMER_GM_BRIDGE_PRODUCED, mode=2)
                            if is_aiv():
                                vec_sync_block_wait(PIPE.S, STANDALONE_CONSUMER_GM_BRIDGE_PRODUCED, mode=2)
                                if sub == 0:
                                    mem_copy(bridge, qk_gm[gm_slot : gm_slot + 1, block : block + 1, 0:32, 0:128].reshape(32, 128))
                                else:
                                    mem_copy(bridge, qk_gm[gm_slot : gm_slot + 1, block : block + 1, 32:64, 0:128].reshape(32, 128))
                                vec_pipe_barrier(PIPE.MTE2)
                                vec_sync_block_arrive(PIPE.MTE2, STANDALONE_CONSUMER_GM_BRIDGE_CONSUMED, mode=2)
                            qk = bridge
                        else:
                            dest = bridge.next_write()
                            mem_copy(dest, tile_slice(y, (32, 128), (0, 0)), options=copy_options(dst_subblock=0))
                            mem_copy(dest, tile_slice(y, (32, 128), (1, 0)), options=copy_options(dst_subblock=1))
                            qk = bridge.next_read()
                        value = result.next_write()
                        with vf(mode="simd"):
                            m = reg.full_mask(elem_bits=16)
                            zero = reg.vdups(0.0, dt.bfloat16, mask=m)
                            z = zero
                            for h in d.range(32, unroll=4):
                                hh = reg.vmaxs(reg.vload(qk, h * 128), 0.0, mask=m)
                                wt = reg.vload_broadcast(weights, h)
                                z = reg.vmadd(hh, wt, z, mask=m)
                            bits = reg.vreinterpret(reg.vadd(z, zero, mask=m), dt.uint16)
                            sign = reg.vdups(32768, dt.uint16, mask=m)
                            hi = reg.vbitwise_xor(bits, sign, mask=m)
                            lo = reg.vbitwise_xor(bits, reg.vdups(65535, dt.uint16, mask=m), mask=m)
                            key = reg.vselect(hi, lo, cond_mask=reg.vlt(bits, sign, mask=m))
                            reg.vstore(value, 0, key, m)
                            reg.vmem_bar("vst_vld")
                        val = result.next_read()
                        if sub == which_sub:
                            mem_copy(scores[r : r + 1, ct * 128 : ct * 128 + 128], val)
                    if d.const_expr(gm_bridge):
                        if is_aic():
                            if part < n_tiles_r:
                                n_iters = (n_tiles_r - 1 - part) // per_row + 1
                                drain_n = min(dt.int32(2), n_iters)
                                for _ in d.range(drain_n):
                                    cube_sync_block_wait(PIPE.S, STANDALONE_CONSUMER_GM_BRIDGE_CONSUMED, mode=2)
            else:
                group = block // ntiles
                part = block % ntiles
                # T=7 shares the final pair (5, 6). Suppress the second write of row 5.
                first = min(group * 2, rows - 2)
                r = first + sub
                if block < ntiles * ((rows + 1) // 2) and first < live:
                    mem_copy(
                        from_tensor(ql, dt.uint8, make_layout((64, 64)), data_format="nz"),
                        q[first * 32 : first * 32 + 64, 0:64],
                    )
                    mem_copy(qsl.permute(1, 0), qs[first * 32 : first * 32 + 64, 0:4].view(dtype=dt.float8_e8m0))
                    mem_copy(a, ql, options=copy_options(mx_scale=qsl.permute(1, 0)))
                    mem_copy(head, w[r : r + 1, 0:32])
                    with vf(mode="simd"):
                        fm = reg.update_mask(32)[0]
                        t = reg.vcast(reg.vload(head, 0), dt.bfloat16, mask=fm, reg_layout=reg.RegLayout.ZERO)
                        packed = reg.vpack(reg.vreinterpret_lanes(t, dt.uint32), dt.uint16, part="lower")
                        reg.vstore(weights, 0, reg.vreinterpret(packed, dt.bfloat16), reg.update_mask(32, elem_bits=16)[0])
                        reg.vmem_bar("vst_vld")
                    for nt in d.range(part, (size + 127) // 128, ntiles, unroll=1):
                        if d.const_expr(ratio == 2):
                            # A C2 cache page holds 64 keys. Join two logical pages into
                            # the 128-key MX tile. Duplicate the final page if it is odd.
                            page_data = kl.next_write()
                            page_sf = ksl.next_write()
                            for half in d.range_constexpr(2):
                                at = min(nt * 2 + half, (size - 1) // 64)
                                addr = dt.int64(table[0, at]) * dt.int64(k.stride[0])
                                kt = from_tensor(k, dt.fp4x2_e2m1, make_layout((64, 128)), offset=addr)
                                st = from_tensor(ks, dt.float8_e8m0, make_layout((64, 4)), offset=addr)
                                mem_copy(tile_slice(page_data, (64, 128), (half, 0)), kt)
                                mem_copy(tile_slice(page_sf, (4, 64), (0, half)), st.permute(1, 0))
                        else:
                            page = table[0, nt]
                            addr = dt.int64(page) * dt.int64(k.stride[0])
                            kt = from_tensor(k, dt.fp4x2_e2m1, make_layout((128, 128)), offset=addr)
                            st = from_tensor(ks, dt.float8_e8m0, make_layout((128, 4)), offset=addr)
                            mem_copy(kl.next_write(), kt)
                            mem_copy(ksl.next_write(), st.permute(1, 0))
                        mem_copy(b.next_write(), kl.next_read(), options=copy_options(mx_scale=ksl.next_read()))
                        acc = c.next_write()
                        d.matmul(acc, a, b.next_read(), init=True, mx_mode=True)
                        y = c.next_read()
                        if d.const_expr(gm_bridge):
                            step_idx = (nt - part) // ntiles
                            gm_slot = step_idx & 1
                            if is_aic():
                                if step_idx >= 2:
                                    cube_sync_block_wait(PIPE.S, STANDALONE_CONSUMER_GM_BRIDGE_CONSUMED, mode=2)
                                mem_copy(qk_gm[gm_slot : gm_slot + 1, block : block + 1, 0:64, 0:128].reshape(64, 128), y)
                                cube_sync_block_arrive(PIPE.FIXPIPE, STANDALONE_CONSUMER_GM_BRIDGE_PRODUCED, mode=2)
                            if is_aiv():
                                vec_sync_block_wait(PIPE.S, STANDALONE_CONSUMER_GM_BRIDGE_PRODUCED, mode=2)
                                if sub == 0:
                                    mem_copy(bridge, qk_gm[gm_slot : gm_slot + 1, block : block + 1, 0:32, 0:128].reshape(32, 128))
                                else:
                                    mem_copy(bridge, qk_gm[gm_slot : gm_slot + 1, block : block + 1, 32:64, 0:128].reshape(32, 128))
                                vec_pipe_barrier(PIPE.MTE2)
                                vec_sync_block_arrive(PIPE.MTE2, STANDALONE_CONSUMER_GM_BRIDGE_CONSUMED, mode=2)
                            qk = bridge
                        else:
                            dest = bridge.next_write()
                            mem_copy(dest, tile_slice(y, (32, 128), (0, 0)), options=copy_options(dst_subblock=0))
                            mem_copy(dest, tile_slice(y, (32, 128), (1, 0)), options=copy_options(dst_subblock=1))
                            qk = bridge.next_read()
                        value = result.next_write()
                        with vf(mode="simd"):
                            m = reg.full_mask(elem_bits=16)
                            zero = reg.vdups(0.0, dt.bfloat16, mask=m)
                            z = zero
                            for h in d.range(32, unroll=4):
                                hh = reg.vmaxs(reg.vload(qk, h * 128), 0.0, mask=m)
                                wt = reg.vload_broadcast(weights, h)
                                z = reg.vmadd(hh, wt, z, mask=m)
                            bits = reg.vreinterpret(reg.vadd(z, zero, mask=m), dt.uint16)
                            sign = reg.vdups(32768, dt.uint16, mask=m)
                            hi = reg.vbitwise_xor(bits, sign, mask=m)
                            lo = reg.vbitwise_xor(bits, reg.vdups(65535, dt.uint16, mask=m), mask=m)
                            key = reg.vselect(hi, lo, cond_mask=reg.vlt(bits, sign, mask=m))
                            reg.vstore(value, 0, key, m)
                            reg.vmem_bar("vst_vld")
                        val = result.next_read()
                        if r >= group * 2:
                            mem_copy(scores[r : r + 1, nt * 128 : nt * 128 + 128], val)
                    if d.const_expr(gm_bridge):
                        if is_aic():
                            n_tiles_tot = (size + 127) // 128
                            if part < n_tiles_tot:
                                n_iters = (n_tiles_tot - 1 - part) // ntiles + 1
                                drain_n = min(dt.int32(2), n_iters)
                                for _ in d.range(drain_n):
                                    cube_sync_block_wait(PIPE.S, STANDALONE_CONSUMER_GM_BRIDGE_CONSUMED, mode=2)
            # Only AIV MTE3 produces the score workspace. All 64 AIVs join,
            # including idle tiles. Its only readers are AIV MTE2 transfers.
            vec_sync_block_arrive(PIPE.MTE3, STANDALONE_CONSUMER_SCORE_READY, mode=0)
            vec_sync_block_wait(PIPE.MTE2, STANDALONE_CONSUMER_SCORE_READY, mode=0)
        row = block * 2 + sub
        output = Buffer(MemLoc.UB, dt.int32, make_layout((1, 512)))
        total = Buffer(MemLoc.UB, dt.int32, make_layout((8,)))
        data = Buffer(MemLoc.UB, dt.uint16, make_layout((1, 32768)))
        ids = Buffer(MemLoc.UB, dt.int32, make_layout((1, 2048)))
        keys = Buffer(MemLoc.UB, dt.uint16, make_layout((16384,)))
        sorted16 = Buffer(MemLoc.UB, dt.uint16, make_layout((512,)))
        tmp = Buffer(MemLoc.UB, dt.uint16, make_layout((16384,)))
        if row < rows:
            limit = dt.int32(0)
            if row < live:
                if d.const_expr(ratio == 2):
                    limit = max(dt.int32(0), min((dt.int32(pos[row]) + 1) // 2, size))
                else:
                    limit = max(dt.int32(0), min(dt.int32(pos[row]) + 1, size - live + dt.int32(row) + 1))
            if size <= 512 or row >= live:
                with vf(mode="simd"):
                    fm = reg.full_mask()
                    for i in range(8):
                        col = reg.varange(i * 64, dt.int32)
                        reg.vstore(
                            output,
                            i * 64,
                            reg.vselect(col, reg.vdups(-1, dt.int32, mask=fm), cond_mask=reg.vlts(col, limit, mask=fm)),
                            fm,
                        )
                    reg.vstore_first(total, 0, reg.vdups(limit, dt.int32, mask=fm))
                    reg.vmem_bar("vst_vld")
            else:
                extent = dt.int32(0)
                ub_len = dt.int32(512)
                seen = dt.int32(0)
                count = dt.int32(0)
                if d.const_expr(ratio == 2):
                    extent = ((size + 255) // 256) * 256
                    ub_len = extent
                    seen = (size * 2 + length[0] - live + dt.int32(row) + 1) // 2
                    key_row = from_tensor(keys, dt.uint16, make_layout((1, 16384)))
                    mem_copy(key_row[0:1, 0:extent], scores[row : row + 1, 0:extent])
                    vec_pipe_barrier(PIPE.ALL)
                    with vf(mode="simd"):
                        m = reg.full_mask(elem_bits=16)
                        for j in range(3):
                            off = extent - 384 + j * 128
                            valid = reg.vlts(reg.varange(off, dt.uint16), dt.uint16(seen), mask=m)
                            reg.vstore(
                                keys,
                                off,
                                reg.vselect(reg.vload(keys, off), reg.vdups(0, dt.uint16, mask=m), cond_mask=valid),
                                m,
                            )
                        reg.vmem_bar("vst_vld")
                elif d.const_expr(ratio == 1) and size > 32768:
                    count = length[row, 0]
                    ub_len = max(512, ((count + 31) // 32) * 256)
                    n_copy = min(ub_len, ((count + 15) // 16) * 128)
                    seen = size - live + dt.int32(row) + 1
                    key_row = from_tensor(keys, dt.uint16, make_layout((1, 16384)))
                    if n_copy > 0:
                        mem_copy(key_row[0:1, 0:n_copy], scores[row : row + 1, 0:n_copy])
                    mem_copy(ids, cand[row : row + 1, 0:2048])
                    vec_pipe_barrier(PIPE.ALL)
                    with vf(mode="simd"):
                        fm = reg.full_mask()
                        zero32 = reg.vdups(0, dt.int32, mask=fm)
                        c_toks = count * 8
                        for i in range(ub_len // 64):
                            ix = reg.varange(i * 64, dt.int32)
                            blk = reg.vshr(reg.vreinterpret_lanes(ix, dt.uint32), 3, mask=fm)
                            rem = reg.vbitwise_and(ix, reg.vdups(7, dt.int32, mask=fm), mask=fm)
                            blk_c = reg.vbitwise_and(blk, reg.vdups(2047, dt.uint32, mask=fm), mask=fm)
                            bid = reg.vgather(ids, blk_c, mask=fm)
                            tok = reg.vadd(reg.vshl(bid, 3, mask=fm), rem, mask=fm)
                            kv = reg.vreinterpret_lanes(
                                reg.vload_unpack(keys, i * 64, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.int32
                            )
                            kv = reg.vselect(kv, zero32, cond_mask=reg.vlts(ix, c_toks, mask=fm))
                            kv = reg.vselect(kv, zero32, cond_mask=reg.vges(tok, dt.int32(0), mask=fm))
                            kv = reg.vselect(kv, zero32, cond_mask=reg.vlts(tok, seen, mask=fm))
                            reg.vstore_pack(
                                keys,
                                i * 64,
                                reg.vreinterpret_lanes(kv, dt.uint16),
                                fm,
                                pack_mode=reg.PackMode.B32_TO_B16,
                            )
                        reg.vmem_bar("vst_vld")
                    _rank(keys, ub_len, tmp)
                    data1d = from_tensor(data, dt.uint16, make_layout((32768,)))
                    with vf(mode="simd"):
                        m16 = reg.full_mask(elem_bits=16)
                        fm = reg.full_mask()
                        for tile in range(ub_len // 128):
                            reg.vstore(data, tile * 128, reg.vdups(0, dt.uint16, mask=m16), m16)
                        for i in range(4):
                            reg.vstore(sorted16, i * 128, reg.vdups(65535, dt.uint16, mask=m16), m16)
                        reg.vmem_bar("vst_vld")
                        ones16 = reg.vdups(1, dt.uint16, mask=m16)
                        c_toks = count * 8
                        for i in range(8):
                            ix = reg.vreinterpret_lanes(
                                reg.vload_unpack(tmp, i * 64, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.int32
                            )
                            blk = reg.vshr(reg.vreinterpret_lanes(ix, dt.uint32), 3, mask=fm)
                            rem = reg.vbitwise_and(ix, reg.vdups(7, dt.int32, mask=fm), mask=fm)
                            blk_c = reg.vbitwise_and(blk, reg.vdups(2047, dt.uint32, mask=fm), mask=fm)
                            bid = reg.vgather(ids, blk_c, mask=fm)
                            tok = reg.vadd(reg.vshl(bid, 3, mask=fm), rem, mask=fm)
                            ix_m = reg.vselect(ix, reg.vdups(65535, dt.int32, mask=fm), cond_mask=reg.vlts(ix, c_toks, mask=fm))
                            ix_m = reg.vselect(ix_m, reg.vdups(65535, dt.int32, mask=fm), cond_mask=reg.vges(tok, dt.int32(0), mask=fm))
                            ix_m = reg.vselect(ix_m, reg.vdups(65535, dt.int32, mask=fm), cond_mask=reg.vlts(tok, limit, mask=fm))
                            reg.vstore_pack(
                                tmp,
                                i * 64,
                                reg.vreinterpret_lanes(ix_m, dt.uint16),
                                fm,
                                pack_mode=reg.PackMode.B32_TO_B16,
                            )
                        reg.vmem_bar("vst_vld")
                        for j in range(4):
                            ix16 = reg.vload(tmp, j * 128)
                            reg.vscatter(data1d, ones16, ix16, mask=reg.vlts(ix16, dt.uint16(16384), mask=m16))
                        reg.vmem_bar("vst_vld")
                        u = reg.vsqueeze_and_storeunalign_init(sorted16)
                        counts = reg.vdups(0, dt.uint16, mask=m16)
                        for part_ix in range(ub_len // 128):
                            flag = reg.vload(data, part_ix * 128)
                            counts = reg.vadd(counts, flag, mask=m16)
                            cand_pos = reg.varange(part_ix * 128, dt.uint16)
                            reg.vsqueeze_and_storeunalign(sorted16, 0, cand_pos, u, mask=reg.veqs(flag, 1, mask=m16))
                        reg.vsqueeze_and_storeunalign_finalize(sorted16, 0, u)
                        packed = reg.vreinterpret_lanes(counts, dt.uint32)
                        total32 = reg.vadd(
                            reg.vbitwise_and(packed, reg.vdups(65535, dt.uint32, mask=fm), mask=fm),
                            reg.vshr(packed, 16, mask=fm),
                            mask=fm,
                        )
                        reg.vstore_first(total, 0, reg.vreinterpret(reg.vreduce_sum(total32, mask=fm), dt.int32))
                        reg.vmem_bar("vst_vld")
                        for i in range(8):
                            ix32 = reg.vreinterpret_lanes(
                                reg.vload_unpack(sorted16, i * 64, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.int32
                            )
                            blk = reg.vshr(reg.vreinterpret_lanes(ix32, dt.uint32), 3, mask=fm)
                            rem = reg.vbitwise_and(ix32, reg.vdups(7, dt.int32, mask=fm), mask=fm)
                            blk_c = reg.vbitwise_and(blk, reg.vdups(2047, dt.uint32, mask=fm), mask=fm)
                            bid = reg.vgather(ids, blk_c, mask=fm)
                            tok32 = reg.vadd(reg.vshl(bid, 3, mask=fm), rem, mask=fm)
                            reg.vstore(
                                output,
                                i * 64,
                                reg.vselect(
                                    reg.vdups(-1, dt.int32, mask=fm), tok32, cond_mask=reg.veqs(ix32, 65535, mask=fm)
                                ),
                                fm,
                            )
                        reg.vmem_bar("vst_vld")
                else:
                    count = length[row, 0]
                    extent = ((size + 127) // 128) * 128
                    ub_len = max(512, ((count + 31) // 32) * 256)
                    seen = size - live + dt.int32(row) + 1
                    mem_copy(data[0:1, 0:extent], scores[row : row + 1, 0:extent])
                    mem_copy(ids, cand[row : row + 1, 0:2048])
                    vec_pipe_barrier(PIPE.ALL)
                    # Gather two adjacent scores per uint32. Mask partial final blocks and odd tails.
                    packed_data = from_tensor(data, dt.uint32, make_layout((16384,)))
                    packed_keys = from_tensor(keys, dt.uint32, make_layout((8192,)))
                    with vf(mode="simd"):
                        fm = reg.full_mask()
                        lane = reg.varange(0, dt.uint32)
                        subpos = reg.vbitwise_and(lane, reg.vdups(3, dt.uint32, mask=fm), mask=fm)
                        for i in range(ub_len // 128):
                            blockidx = reg.vadds(reg.vshr(lane, 2, mask=fm), dt.uint32(i * 16), mask=fm)
                            blk = reg.vreinterpret(reg.vgather(ids, blockidx, mask=fm), dt.uint32)
                            idx = reg.vadd(reg.vshl(blk, 2, mask=fm), subpos, mask=fm)
                            addr = reg.vbitwise_and(idx, reg.vdups(16383, dt.uint32, mask=fm), mask=fm)
                            pair = reg.vgather(packed_data, addr, mask=fm)
                            zero32 = reg.vdups(0, dt.uint32, mask=fm)
                            keep = reg.vselect(pair, zero32, cond_mask=reg.vlts(blockidx, dt.uint32(count), mask=fm))
                            words = reg.vselect(
                                keep, zero32, cond_mask=reg.vlts(idx, dt.uint32((seen + 1) // 2), mask=fm)
                            )
                            low = reg.vbitwise_and(words, reg.vdups(65535, dt.uint32, mask=fm), mask=fm)
                            reg.vstore(
                                packed_keys,
                                i * 64,
                                reg.vselect(words, low, cond_mask=reg.vlts(idx, dt.uint32(seen // 2), mask=fm)),
                                fm,
                            )
                        reg.vmem_bar("vst_vld")
                if not (d.const_expr(ratio == 1) and size > 32768):
                    _rank(keys, ub_len, tmp)
                    data1d = from_tensor(data, dt.uint16, make_layout((32768,)))
                    if d.const_expr(ratio == 2):
                        bound16 = dt.uint16(max(dt.int32(0), min(seen, limit)))
                    with vf(mode="simd"):
                        m16 = reg.full_mask(elem_bits=16)
                        fm = reg.full_mask()
                        for tile in range(extent // 128):
                            reg.vstore(data, tile * 128, reg.vdups(0, dt.uint16, mask=m16), m16)
                        for i in range(4):
                            reg.vstore(sorted16, i * 128, reg.vdups(65535, dt.uint16, mask=m16), m16)
                        reg.vmem_bar("vst_vld")
                        ones16 = reg.vdups(1, dt.uint16, mask=m16)
                        if d.const_expr(ratio == 2):
                            for j in range(4):
                                ix16 = reg.vload(tmp, j * 128)
                                reg.vscatter(data1d, ones16, ix16, mask=reg.vlts(ix16, bound16, mask=m16))
                        else:
                            for i in range(8):
                                ix = reg.vreinterpret_lanes(
                                    reg.vload_unpack(tmp, i * 64, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.int32
                                )
                                blk = reg.vshr(reg.vreinterpret_lanes(ix, dt.uint32), 3, mask=fm)
                                rem = reg.vbitwise_and(ix, reg.vdups(7, dt.int32, mask=fm), mask=fm)
                                blk_c = reg.vbitwise_and(blk, reg.vdups(2047, dt.uint32, mask=fm), mask=fm)
                                bid = reg.vgather(ids, blk_c, mask=fm)
                                tok = reg.vadd(reg.vshl(bid, 3, mask=fm), rem, mask=fm)
                                m_ix = reg.vlts(ix, count * 8, mask=fm)
                                m_lo = reg.vges(tok, dt.int32(0), mask=fm)
                                m_hi = reg.vlts(tok, limit, mask=fm)
                                tok_m = reg.vselect(tok, reg.vdups(65535, dt.int32, mask=fm), cond_mask=m_ix)
                                tok_m = reg.vselect(tok_m, reg.vdups(65535, dt.int32, mask=fm), cond_mask=m_lo)
                                tok_m = reg.vselect(tok_m, reg.vdups(65535, dt.int32, mask=fm), cond_mask=m_hi)
                                reg.vstore_pack(
                                    tmp,
                                    i * 64,
                                    reg.vreinterpret_lanes(tok_m, dt.uint16),
                                    fm,
                                    pack_mode=reg.PackMode.B32_TO_B16,
                                )
                            reg.vmem_bar("vst_vld")
                            for j in range(4):
                                tok16 = reg.vload(tmp, j * 128)
                                reg.vscatter(data1d, ones16, tok16, mask=reg.vlts(tok16, dt.uint16(32768), mask=m16))
                        reg.vmem_bar("vst_vld")
                        fm = reg.full_mask()
                        m16 = reg.full_mask(elem_bits=16)
                        u = reg.vsqueeze_and_storeunalign_init(sorted16)
                        counts = reg.vdups(0, dt.uint16, mask=m16)
                        for part in range(extent // 128):
                            flag = reg.vload(data, part * 128)
                            counts = reg.vadd(counts, flag, mask=m16)
                            token = reg.varange(part * 128, dt.uint16)
                            reg.vsqueeze_and_storeunalign(sorted16, 0, token, u, mask=reg.veqs(flag, 1, mask=m16))
                        reg.vsqueeze_and_storeunalign_finalize(sorted16, 0, u)
                        packed = reg.vreinterpret_lanes(counts, dt.uint32)
                        total32 = reg.vadd(
                            reg.vbitwise_and(packed, reg.vdups(65535, dt.uint32, mask=fm), mask=fm),
                            reg.vshr(packed, 16, mask=fm),
                            mask=fm,
                        )
                        reg.vstore_first(total, 0, reg.vreinterpret(reg.vreduce_sum(total32, mask=fm), dt.int32))
                        reg.vmem_bar("vst_vld")
                        for i in range(8):
                            token32 = reg.vreinterpret_lanes(
                                reg.vload_unpack(sorted16, i * 64, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.int32
                            )
                            reg.vstore(
                                output,
                                i * 64,
                                reg.vselect(
                                    reg.vdups(-1, dt.int32, mask=fm), token32, cond_mask=reg.veqs(token32, 65535, mask=fm)
                                ),
                                fm,
                            )
                        reg.vmem_bar("vst_vld")
            mem_copy(out[row : row + 1, 0:512], output)
            mem_copy(lens[row : row + 1,], total[0:1,])

    @host
    def run(
        q: Tensor,
        qs: Tensor,
        w: Tensor,
        k: Tensor,
        ks: Tensor,
        table: Tensor,
        pos: Tensor,
        cu: Tensor,
        used: Tensor,
        cand: Tensor,
        length: Tensor,
        scores: Tensor,
        out: Tensor,
        lens: Tensor,
        gather: Tensor,
    ):
        _reindex[blocks](q, qs, w, k, ks, table, pos, cu, used, cand, length, scores, out, lens, gather)

    S = d.TensorSpec
    idx_pages = d.Dim("IDX_PAGES", min=1)
    idx_pitch = d.Dim("IDX_PITCH", min=1)
    idx_cap = d.Dim("IDX_CAP", min=1)
    specs = (
        S((rows * 32, 64), dt.uint8),
        S((rows * 32, 4), dt.uint8),
        S((rows, 32), dt.float32),
        S((idx_pages, 8192 // ratio), dt.uint8, stride=(idx_pitch, 1)),
        S((idx_pages, 512 // ratio), dt.uint8, stride=(idx_pitch, 1)),
        S((1, idx_cap), dt.int32),
        S((rows,), dt.int64 if pdtype == torch.int64 else dt.int32),
        S((2,), dt.int32),
        S((1,), dt.int32),
        S((rows, 2048), dt.int32),
        S((rows, 1) if ratio == 1 else (1,), dt.int32),
        S((rows, 32768), dt.uint16),
        S((rows, 512), dt.int32),
        S((rows,), dt.int32),
        S((rows * 128, 8704), dt.uint8),
    )

    if body_only:
        return _reindex, specs

    if prefix_stride is not None:
        from .qkv_prelude import compile_qkv_prelude

        write_short_indices = _write_short_indices_body()
        from cannbotdsl.ops.sync import cube_pipe_barrier

        project, prefix = compile_qkv_prelude(rows, prefix_stride, False, indexed=True, body_only=True)

        direct, _ = compile_qkv_prelude(rows, prefix_stride, False, body_only=True)

        @kernel(schedmode=1)
        def _source_consumer(
            x_fp8: Tensor,
            x_sf: Tensor,
            w_qkv_nz: Tensor,
            ws_qkv_32: Tensor,
            q_gamma: Tensor,
            kv_gamma: Tensor,
            w_qb_nz: Tensor,
            ws_qb: Tensor,
            cos: Tensor,
            sin: Tensor,
            slots: Tensor,
            cache: Tensor,
            comb_scr: Tensor,
            q_scale_pad: Tensor,
            q_quant: Tensor,
            q_scale: Tensor,
            q_norm: Tensor,
            q_out: Tensor,
            gap_u32: dt.int64,
            q_eps: dt.float32,
            kv_eps: dt.float32,
            h_bf16: Tensor,
            iq_nz: Tensor,
            iq_sf: Tensor,
            iw_nz: Tensor,
            w_part: Tensor,
            iq_out: Tensor,
            is_out: Tensor,
            iw_out: Tensor,
            q: Tensor,
            qs: Tensor,
            w: Tensor,
            k: Tensor,
            ks: Tensor,
            table: Tensor,
            pos: Tensor,
            cu: Tensor,
            used: Tensor,
            cand: Tensor,
            length: Tensor,
            scores: Tensor,
            out: Tensor,
            lens: Tensor,
            gather: Tensor,
        ):
            if used[0] <= 512:
                direct(
                    x_fp8,
                    x_sf,
                    w_qkv_nz,
                    ws_qkv_32,
                    q_gamma,
                    kv_gamma,
                    w_qb_nz,
                    ws_qb,
                    cos,
                    sin,
                    slots,
                    cache,
                    comb_scr,
                    q_scale_pad,
                    q_quant,
                    q_scale,
                    q_norm,
                    q_out,
                    gap_u32,
                    q_eps,
                    kv_eps,
                )
                write_short_indices(rows, used, pos, cu, out, lens)
            else:
                d.onchip_rewind(reset_sync_id=True)
                project(
                    x_fp8,
                    x_sf,
                    w_qkv_nz,
                    ws_qkv_32,
                    q_gamma,
                    kv_gamma,
                    w_qb_nz,
                    ws_qb,
                    cos,
                    sin,
                    slots,
                    cache,
                    comb_scr,
                    q_scale_pad,
                    q_quant,
                    q_scale,
                    q_norm,
                    q_out,
                    gap_u32,
                    q_eps,
                    kv_eps,
                    h_bf16,
                    iq_nz,
                    iq_sf,
                    iw_nz,
                    w_part,
                    iq_out,
                    is_out,
                    iw_out,
                )
                cube_pipe_barrier(PIPE.ALL)
                vec_pipe_barrier(PIPE.ALL)
                global_sync_all()
                d.onchip_rewind(reset_sync_id=False)
                _reindex(q, qs, w, k, ks, table, pos, cu, used, cand, length, scores, out, lens, gather)

        @host
        def launch_source(
            x_fp8: Tensor,
            x_sf: Tensor,
            w_qkv_nz: Tensor,
            ws_qkv_32: Tensor,
            q_gamma: Tensor,
            kv_gamma: Tensor,
            w_qb_nz: Tensor,
            ws_qb: Tensor,
            cos: Tensor,
            sin: Tensor,
            slots: Tensor,
            cache: Tensor,
            comb_scr: Tensor,
            q_scale_pad: Tensor,
            q_quant: Tensor,
            q_scale: Tensor,
            q_norm: Tensor,
            q_out: Tensor,
            gap_u32: dt.int64,
            q_eps: dt.float32,
            kv_eps: dt.float32,
            h_bf16: Tensor,
            iq_nz: Tensor,
            iq_sf: Tensor,
            iw_nz: Tensor,
            w_part: Tensor,
            iq_out: Tensor,
            is_out: Tensor,
            iw_out: Tensor,
            q: Tensor,
            qs: Tensor,
            w: Tensor,
            k: Tensor,
            ks: Tensor,
            table: Tensor,
            pos: Tensor,
            cu: Tensor,
            used: Tensor,
            cand: Tensor,
            length: Tensor,
            scores: Tensor,
            out: Tensor,
            lens: Tensor,
            gather: Tensor,
        ):
            _source_consumer[32](
                x_fp8,
                x_sf,
                w_qkv_nz,
                ws_qkv_32,
                q_gamma,
                kv_gamma,
                w_qb_nz,
                ws_qb,
                cos,
                sin,
                slots,
                cache,
                comb_scr,
                q_scale_pad,
                q_quant,
                q_scale,
                q_norm,
                q_out,
                gap_u32,
                q_eps,
                kv_eps,
                h_bf16,
                iq_nz,
                iq_sf,
                iw_nz,
                w_part,
                iq_out,
                is_out,
                iw_out,
                q,
                qs,
                w,
                k,
                ks,
                table,
                pos,
                cu,
                used,
                cand,
                length,
                scores,
                out,
                lens,
                gather,
            )

        return d.compile(launch_source, *prefix, *specs)
    return d.compile(run, *specs)


def run_qkv_source_consumer(
    x_fp8: torch.Tensor,
    x_scale: torch.Tensor,
    qkv_weight: torch.Tensor,
    qkv_scale: torch.Tensor,
    q_gamma: torch.Tensor,
    kv_gamma: torch.Tensor,
    qb_weight: torch.Tensor,
    qb_scale: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    slots: torch.Tensor,
    cache: torch.Tensor,
    combined: torch.Tensor,
    padded_scale: torch.Tensor,
    q_quant: torch.Tensor,
    q_scale: torch.Tensor,
    q_norm: torch.Tensor,
    q_out: torch.Tensor,
    gap_units: int,
    q_eps: float,
    kv_eps: float,
    *,
    scale_stride: int,
    hidden: torch.Tensor,
    index_weight: torch.Tensor,
    index_scale: torch.Tensor,
    index_head_weight: torch.Tensor,
    index_weight_partial: torch.Tensor,
    index_query: torch.Tensor,
    index_query_scales: torch.Tensor,
    index_query_weight: torch.Tensor,
    key: torch.Tensor,
    key_scales: torch.Tensor,
    table: torch.Tensor,
    positions: torch.Tensor,
    cu: torch.Tensor,
    used: torch.Tensor,
    candidates: torch.Tensor,
    counts: torch.Tensor,
    scores: torch.Tensor,
    out: torch.Tensor,
    lengths: torch.Tensor,
) -> torch.Tensor:
    """Write SWA KV, project Q, and publish C1 TopK in one six-row launch.

    Use the same first 21 arguments as `run_qkv_prelude` with no BF16
    intermediate output. The caller checks the packed TP8 layouts and orders
    the current request's L20 candidate producer before launch. Use
    `pack_qb_32aic_1d_nz` on the dense Indexer Q-B weight and its byte scales
    to prepare `index_weight` and `index_scale` before graph capture. Pass the
    BF16 [32, 5120] NZ head weight as `index_head_weight`.

    All output and scratch buffers are caller-owned. The index weight partial
    is FP32 [96, 32]. Supply the projection's packed index outputs as
    [6, 2048], [6, 128], and [6, 32], and uint16 scores as [6, 32768].
    For context up to 512 the kernel writes direct chronological indices and
    leaves the index projection and score scratch unused.

    Return the BF16 [6, 8, 512] view of `q_out`.
    """
    rows = 6
    if x_fp8.shape[0] != rows or positions.shape != (rows,) or scale_stride not in (rows, 32):
        raise ValueError("C1 QKV consumer requires six rows and scale stride 6 or 32")
    query = q_out.view(rows, 8, 512)
    stream_grid(torch.npu.current_stream(), TRACK_F_GRID)
    program = compile_source_consumer(
        rows,
        key.shape[0],
        key.stride(0),
        table.shape[1],
        positions.dtype,
        prefix_stride=scale_stride,
        score_ring_depth=4,
    )
    program(
        x_fp8,
        x_scale,
        qkv_weight,
        qkv_scale,
        q_gamma,
        kv_gamma,
        qb_weight,
        qb_scale,
        cos,
        sin,
        slots,
        cache,
        combined,
        padded_scale,
        q_quant,
        q_scale,
        q_norm,
        q_out,
        gap_units,
        q_eps,
        kv_eps,
        hidden,
        index_weight,
        index_scale,
        index_head_weight,
        index_weight_partial,
        index_query,
        index_query_scales,
        index_query_weight,
        index_query.view(rows * 32, 64),
        index_query_scales.view(rows * 32, 4),
        index_query_weight,
        key.flatten(1),
        key_scales.flatten(1),
        table,
        positions,
        cu,
        used,
        candidates.view(rows, 2048),
        counts,
        scores,
        out,
        lengths.view(rows),
        scores.new_empty((rows * 128, 8704), dtype=torch.uint8),
    )
    return query


def supports_source_consumer(
    q, qs, w, cache, common, pos, candidates, counts, out, lengths, *, ratio=1, cube_cores: int = 32
):
    """BS1 Flash C2 or a C1 consumer tied to the current L20 producer."""

    rows = q.shape[0]
    if rows not in (6, 7) or len(cache) != (2 if ratio == 2 else 3) or cube_cores != 32:
        return False
    k, ks = cache[:2]
    table, cu, used = common["block_table"], common["cu_seqlens_q"], common["seqused_k"]
    if table is None or table.ndim != 2 or table.shape[0] != 1 or not 4 <= table.shape[1] <= (8208 if ratio == 1 else 256):
        return False
    if pos.dtype not in (torch.int32, torch.int64):
        return False
    pages = k.shape[0]
    if (
        k.shape != (pages, 128 // ratio, 1, 64)
        or ks.shape != (pages, 128 // ratio, 1, 4)
        or (ratio == 1 and cache[2].shape != (pages, 16, 1, 544))
        or k.stride()[1:] != (64, 64, 1)
        or ks.stride()[1:] != (4, 4, 1)
        or k.stride(0) != ks.stride(0)
        or k.stride(0) < 8192 // ratio
        or k.stride(0) % 32
        or k.dtype != torch.uint8
        or ks.dtype != torch.uint8
        or k.device != q.device
        or ks.device != q.device
        or q.device.type != "npu"
    ):
        return False
    tensors = (
        (q, (rows, 32, 64), torch.uint8),
        (qs, (rows, 32, 2, 2), torch.uint8),
        (w, (rows, 32), torch.float32),
        (pos, (rows,), pos.dtype),
        (cu, (2,), torch.int32),
        (used, (1,), torch.int32),
        (table, table.shape, torch.int32),
        (candidates, (rows, 1, 2048), torch.int32),
        (counts, (1,) if ratio == 2 else (rows, 1), torch.int32),
        (out, (rows, 512), torch.int32),
        (lengths, (rows, 1), torch.int32),
    )
    return all(
        a is not None and a.shape == shape and a.dtype == dtype and a.device == q.device and a.is_contiguous()
        for a, shape, dtype in tensors
    )


def run_source_consumer(
    q: torch.Tensor,
    scales: torch.Tensor,
    weight: torch.Tensor,
    key: torch.Tensor,
    key_scales: torch.Tensor,
    table: torch.Tensor,
    positions: torch.Tensor,
    cu: torch.Tensor,
    used: torch.Tensor,
    candidates: torch.Tensor,
    counts: torch.Tensor,
    scores: torch.Tensor,
    out: torch.Tensor,
    lengths: torch.Tensor,
    *,
    ratio: int = 1,
    score_ring_depth: int = 4,
) -> None:
    """Run ordered BF16-score TopK for the caller's packed C1 or C2 buffers."""
    rows = positions.numel()
    compile_source_consumer(
        rows,
        key.shape[0],
        key.stride(0),
        table.shape[1],
        positions.dtype,
        ratio,
        score_ring_depth=score_ring_depth,
        grid=stream_grid(torch.npu.current_stream()),
    )(
        q.view(rows * 32, 64),
        scales.view(rows * 32, 4),
        weight,
        key.flatten(1),
        key_scales.flatten(1),
        table,
        positions,
        cu,
        used,
        candidates.view(rows, 2048),
        counts,
        scores,
        out,
        lengths.view(rows),
        scores.new_empty((rows * 128, 8704), dtype=torch.uint8),
    )
