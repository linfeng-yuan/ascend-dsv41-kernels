# SPDX-License-Identifier: Apache-2.0
"""MIX BF16 LMHead fusing HcPost-Collapse + RMSNorm (+ hidden aux means + optional greedy winners).

The stream chooses a 28/56, 32/64 or 36/72 specialization. T=6 needs
60 logical vector jobs. On 28/56 the first four workers retain an extra
BF16 tile and gamma slice in UB across the common RMS barrier.

Original 32/64 schedule:
- 60 AIVs (T=6) or 50 AIVs (T=5) run bit-exact FP32 HcPost collapse + RMSNorm (~5.5 us).
- Concurrently, 32 AICs prefetch the first 4 BF16 LMHead weight blocks (256 KiB) into a
  depth-5 L1 RingBuffer, hiding the entire collapse+norm latency behind HBM weight reads.
- After AIV->AIC handshake, AICs run the 4-tile BF16 GEMM with continuous 4-block lookahead
  across all 4 tiles, while AIVs execute 3x Target aux_hidden_states means (and optional
  R22 greedy argmax stripes) completely hidden in the AIC shadow.
"""

from collections.abc import Callable
from typing import Any

import torch

from .._internal.ascendc import program
from .._internal.checks import check_device, check_tensor
from .._internal.core_grid import VOCAB_TILES, CoreGrid, stream_grid
from .._internal.programs import device_program
from .._internal.sync_contract import LMHEAD_GREEDY_STRIPES

_MIX_RMS_SYNC = 4
_MIX_NORM_SYNC = 5


@device_program
def _compile_mix_dsl(rows: int, has_aux: bool, greedy: bool, grid: CoreGrid) -> Callable[..., Any]:
    """Compile one MIX BF16 LMHead kernel for 5 draft rows or 6 target rows."""
    import cannbotdsl as d
    from cannbotdsl import (
        PIPE,
        Buffer,
        MemLoc,
        Tensor,
        copy_options,
        get_block_idx,
        get_subblock_id,
        host,
        is_aic,
        is_aiv,
        jit,
        kernel,
        mem_copy,
        scalar,
    )
    from cannbotdsl import dtypes as dt
    from cannbotdsl.lang import vf
    from cannbotdsl.lang.constexpr import range_constexpr
    from cannbotdsl.ops import reg
    from cannbotdsl.ops.cube import set_mmad_direction
    from cannbotdsl.ops.matmul import matmul
    from cannbotdsl.ops.reg.cast import RoundingMode
    from cannbotdsl.ops.sync import BlockSync, onchip_rewind, vec_pipe_barrier
    from cannbotdsl.ring_buffer import RingBuffer
    from cannbotdsl.tensor import from_tensor, make_layout, tile_slice

    num_aic, num_aiv = grid.num_aic, grid.num_aiv
    vec_waves = grid.vector_waves(rows)
    waves = grid.vocab_waves
    # Four 4096-column notifications match the 32-wide schedule only.
    early_greedy = num_aic == 32

    @jit
    def _greedy_reduce(out, stats, aiv):
        row, stripe = aiv // 8, aiv % 8
        start = stripe * 2048
        width = dt.int64(2048) if stripe < 7 else dt.int64(1824)
        ub = Buffer(MemLoc.UB, dt.bfloat16, make_layout((2048,)))
        result = Buffer(MemLoc.UB, dt.float32, make_layout((8,)))
        if stripe < 7:
            mem_copy(ub, out[row : row + 1, start : start + 2048].reshape(2048))
        else:
            mem_copy(ub[:1824], out[row : row + 1, start : start + 1824].reshape(1824))
        vec_pipe_barrier(PIPE.ALL)
        with vf(mode="simd"):
            mask = reg.full_mask()
            neg = reg.vreinterpret(reg.vdups(dt.int32(-8388608), dtype=dt.int32), dt.float32)
            pad_id = reg.vdups(dt.int32(2147483647), dtype=dt.int32)
            peak, winner = neg, reg.varange(dt.int32(start), dt.int32)
            for i in range(0, 2048, 64):
                lane = reg.varange(dt.int32(i), dt.int32)
                valid = reg.vlts(lane, dt.int32(width), mask=mask)
                raw = reg.vcast(reg.vload_unpack(ub, i, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=mask)
                score = reg.vselect(raw, neg, cond_mask=valid)
                lane = reg.vadds(lane, dt.int32(start), mask=mask)
                take = reg.mask_and(valid, reg.vgt(score, peak, mask=mask), exec_mask=mask)
                peak = reg.vselect(score, peak, cond_mask=take)
                winner = reg.vselect(lane, winner, cond_mask=take)
            value = reg.vdup(reg.vreduce_max(peak, mask=mask), mask=mask)
            valid = reg.veq(peak, value, mask=mask)
            best = reg.vreduce_min(reg.vselect(winner, pad_id, cond_mask=valid), mask=mask)
            reg.vstore_first(result, 0, value)
            reg.vstore_first(result, 1, reg.vcast(reg.vdup(best, mask=mask), dt.float32, mask=mask))
        vec_pipe_barrier(PIPE.ALL)
        dst_bits = from_tensor(stats, dt.uint32, make_layout((96,)))
        bits = from_tensor(result, dt.uint32, make_layout((8,)))
        scalar.vec_store_bypass(dst_bits.ptr(aiv * 2), bits[0])
        scalar.vec_store_bypass(dst_bits.ptr(aiv * 2 + 1), bits[1])
        scalar.data_barrier(scope="gm")

    @kernel(schedmode=1)
    def _mix_post_norm_lmhead(
        x: Tensor,
        res: Tensor,
        post: Tensor,
        comb: Tensor,
        pre: Tensor,
        gamma: Tensor,
        eps: dt.float32,
        w: Tensor,
        norm_gm: Tensor,
        rms_scr: Tensor,
        out: Tensor,
        stats: Tensor,
        aux_in0: Tensor,
        aux_in1: Tensor,
        aux_in2: Tensor,
        aux_out0: Tensor,
        aux_out1: Tensor,
        aux_out2: Tensor,
    ):
        core = dt.int64(get_block_idx())
        sub = dt.int64(get_subblock_id())
        aiv = core * 2 + sub
        s_rms = BlockSync("all_vec_to_vec", flag_id=_MIX_RMS_SYNC)
        s_norm = BlockSync("all_vec_to_cube", flag_id=_MIX_NORM_SYNC)

        if is_aiv():
            hidden = Buffer(MemLoc.UB, dt.bfloat16, make_layout((4, 512)))
            ff = Buffer(MemLoc.UB, dt.bfloat16, make_layout((512,)))
            y_tiles = Buffer(MemLoc.UB, dt.bfloat16, make_layout((vec_waves * 512,)))
            g_tiles = Buffer(MemLoc.UB, dt.bfloat16, make_layout((vec_waves * 512,)))
            mix = Buffer(MemLoc.UB, dt.float32, make_layout((16,)))
            additive = Buffer(MemLoc.UB, dt.float32, make_layout((8,)))
            collapse = Buffer(MemLoc.UB, dt.float32, make_layout((8,)))
            ss_buf = Buffer(MemLoc.UB, dt.float32, make_layout((16,)))
            all_ss = Buffer(MemLoc.UB, dt.float32, make_layout((10, 8)))
            for v in range_constexpr(vec_waves):
                task = aiv + v * num_aiv
                y_bf = y_tiles[v * 512 : (v + 1) * 512]
                g_bf = g_tiles[v * 512 : (v + 1) * 512]
                if task < rows * 10:
                    row = task // 10
                    tile = task % 10
                    col = tile * 512

                    mem_copy(hidden, res.reshape(rows * 4, 5120)[row * 4 : row * 4 + 4, col : col + 512])
                    mem_copy(ff, from_tensor(x, dt.bfloat16, make_layout((512,)), offset=(row * 5120 + col) * 2))
                    mem_copy(g_bf, from_tensor(gamma, dt.bfloat16, make_layout((512,)), offset=col * 2))
                    mem_copy(mix, from_tensor(comb, dt.float32, make_layout((16,)), offset=row * 64))
                    mem_copy(additive[:4], from_tensor(post, dt.float32, make_layout((4,)), offset=row * 16))
                    mem_copy(collapse[:4], from_tensor(pre, dt.float32, make_layout((4,)), offset=row * 16))
                    vec_pipe_barrier(PIPE.ALL)
                    r = hidden.reshape(2048)
                    with vf(mode="simd"):
                        fm = reg.full_mask()
                        ss_acc = reg.vdups(dt.float32(0.0), dtype=dt.float32)
                        for c in d.range(0, 512, 64, unroll=2):
                            r0 = reg.vcast(
                                reg.vload_unpack(r, c, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=fm
                            )
                            r1 = reg.vcast(
                                reg.vload_unpack(r, c + 512, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=fm
                            )
                            r2 = reg.vcast(
                                reg.vload_unpack(r, c + 1024, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                dt.float32,
                                mask=fm,
                            )
                            r3 = reg.vcast(
                                reg.vload_unpack(r, c + 1536, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                dt.float32,
                                mask=fm,
                            )
                            add = reg.vcast(
                                reg.vload_unpack(ff, c, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=fm
                            )

                            h0 = reg.vmul(r0, reg.vload_broadcast(mix, 0), mask=fm)
                            h0 = reg.vmula(h0, r3, reg.vload_broadcast(mix, 12), mask=fm)
                            h0 = reg.vmula(h0, r1, reg.vload_broadcast(mix, 4), mask=fm)
                            h0 = reg.vmula(h0, r2, reg.vload_broadcast(mix, 8), mask=fm)
                            h0 = reg.vmula(h0, add, reg.vload_broadcast(additive, 0), mask=fm)
                            h0 = reg.vcast(
                                reg.vcast(h0, dt.bfloat16, mask=fm, rounding=RoundingMode.RN), dt.float32, mask=fm
                            )
                            p0 = reg.vmul(h0, reg.vload_broadcast(collapse, 0), mask=fm)

                            h1 = reg.vmul(r0, reg.vload_broadcast(mix, 1), mask=fm)
                            h1 = reg.vmula(h1, r3, reg.vload_broadcast(mix, 13), mask=fm)
                            h1 = reg.vmula(h1, r1, reg.vload_broadcast(mix, 5), mask=fm)
                            h1 = reg.vmula(h1, r2, reg.vload_broadcast(mix, 9), mask=fm)
                            h1 = reg.vmula(h1, add, reg.vload_broadcast(additive, 1), mask=fm)
                            h1 = reg.vcast(
                                reg.vcast(h1, dt.bfloat16, mask=fm, rounding=RoundingMode.RN), dt.float32, mask=fm
                            )
                            p1 = reg.vmul(h1, reg.vload_broadcast(collapse, 1), mask=fm)

                            h2 = reg.vmul(r0, reg.vload_broadcast(mix, 2), mask=fm)
                            h2 = reg.vmula(h2, r3, reg.vload_broadcast(mix, 14), mask=fm)
                            h2 = reg.vmula(h2, r1, reg.vload_broadcast(mix, 6), mask=fm)
                            h2 = reg.vmula(h2, r2, reg.vload_broadcast(mix, 10), mask=fm)
                            h2 = reg.vmula(h2, add, reg.vload_broadcast(additive, 2), mask=fm)
                            h2 = reg.vcast(
                                reg.vcast(h2, dt.bfloat16, mask=fm, rounding=RoundingMode.RN), dt.float32, mask=fm
                            )
                            p2 = reg.vmul(h2, reg.vload_broadcast(collapse, 2), mask=fm)

                            h3 = reg.vmul(r0, reg.vload_broadcast(mix, 3), mask=fm)
                            h3 = reg.vmula(h3, r3, reg.vload_broadcast(mix, 15), mask=fm)
                            h3 = reg.vmula(h3, r1, reg.vload_broadcast(mix, 7), mask=fm)
                            h3 = reg.vmula(h3, r2, reg.vload_broadcast(mix, 11), mask=fm)
                            h3 = reg.vmula(h3, add, reg.vload_broadcast(additive, 3), mask=fm)
                            h3 = reg.vcast(
                                reg.vcast(h3, dt.bfloat16, mask=fm, rounding=RoundingMode.RN), dt.float32, mask=fm
                            )
                            p3 = reg.vmul(h3, reg.vload_broadcast(collapse, 3), mask=fm)

                            merged = reg.vadd(reg.vadd(p0, p2, mask=fm), reg.vadd(p1, p3, mask=fm), mask=fm)
                            negzero = reg.veqs(reg.vreinterpret(merged, dt.uint32), dt.uint32(0x80000000), mask=fm)
                            merged = reg.vselect(
                                reg.vdups(dt.float32(0.0), dtype=dt.float32), merged, cond_mask=negzero
                            )
                            bf = reg.vcast(merged, dt.bfloat16, mask=fm, rounding=RoundingMode.RN)
                            reg.vstore_pack(y_bf, c, bf, fm, pack_mode=reg.PackMode.B32_TO_B16)
                            bf_f32 = reg.vcast(bf, dt.float32, mask=fm)
                            ss_acc = reg.vmula(ss_acc, bf_f32, bf_f32, mask=fm)
                        reg.vstore_first(ss_buf, 0, reg.vreduce_sum(ss_acc, mask=fm))
                        reg.vmem_bar(mode="vst_vld")
                    vec_pipe_barrier(PIPE.ALL)
                    mem_copy(
                        from_tensor(rms_scr, dt.float32, make_layout((8,)), offset=(row * 16 + tile) * 32), ss_buf[:8]
                    )
                    vec_pipe_barrier(PIPE.MTE3)
            s_rms.arrive(PIPE.MTE3)
            s_rms.wait(PIPE.MTE2)

            for v in range_constexpr(vec_waves):
                task = aiv + v * num_aiv
                y_bf = y_tiles[v * 512 : (v + 1) * 512]
                g_bf = g_tiles[v * 512 : (v + 1) * 512]
                if task < rows * 10:
                    row = task // 10
                    tile = task % 10
                    col = tile * 512
                    mem_copy(all_ss, from_tensor(rms_scr, dt.float32, make_layout((10, 8)), offset=row * 16 * 32))
                    vec_pipe_barrier(PIPE.ALL)
                    tot = dt.float32(0.0)
                    for k in d.range(10):
                        tot = tot + all_ss[k, 0]
                    mean_sq = tot * dt.float32(1.0 / 5120.0) + eps
                    with vf(mode="simd"):
                        fm = reg.full_mask()
                        inv_v = reg.vdiv(
                            reg.vdups(dt.float32(1.0), dtype=dt.float32),
                            reg.vsqrt(reg.vdups(mean_sq, dtype=dt.float32), mask=fm),
                            mask=fm,
                        )
                        for c in d.range(0, 512, 64, unroll=2):
                            yv = reg.vcast(
                                reg.vload_unpack(y_bf, c, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=fm
                            )
                            gv = reg.vcast(
                                reg.vload_unpack(g_bf, c, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=fm
                            )
                            nv = reg.vmul(reg.vmul(yv, inv_v, mask=fm), gv, mask=fm)
                            reg.vstore_pack(
                                y_bf,
                                c,
                                reg.vcast(nv, dt.bfloat16, mask=fm, rounding=RoundingMode.RN),
                                fm,
                                pack_mode=reg.PackMode.B32_TO_B16,
                            )
                        reg.vmem_bar(mode="vst_vld")
                    vec_pipe_barrier(PIPE.ALL)
                    mem_copy(
                        from_tensor(norm_gm, dt.bfloat16, make_layout((512,)), offset=(row * 5120 + col) * 2), y_bf
                    )
                    vec_pipe_barrier(PIPE.MTE3)
            s_norm.arrive(PIPE.MTE3)

            # Target aux means run 100% hidden in AIV shadow while AICs run BF16 LMHead.
            if d.const_expr(has_aux):
                for v in range_constexpr(vec_waves):
                    task = aiv + v * num_aiv
                    y_bf = y_tiles[v * 512 : (v + 1) * 512]
                    if task < rows * 10:
                        row = task // 10
                        tile = task % 10
                        col = tile * 512
                        for ai in d.range(3, unroll=3):
                            ain = aux_in0 if ai == 0 else (aux_in1 if ai == 1 else aux_in2)
                            aout = aux_out0 if ai == 0 else (aux_out1 if ai == 1 else aux_out2)
                            mem_copy(hidden, ain.reshape(rows * 4, 5120)[row * 4 : row * 4 + 4, col : col + 512])
                            vec_pipe_barrier(PIPE.ALL)
                            r = hidden.reshape(2048)
                            with vf(mode="simd"):
                                fm = reg.full_mask()
                                q = reg.vdups(dt.float32(0.25), dtype=dt.float32)
                                for c in d.range(0, 512, 64, unroll=2):
                                    r0 = reg.vcast(
                                        reg.vload_unpack(r, c, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                        dt.float32,
                                        mask=fm,
                                    )
                                    r1 = reg.vcast(
                                        reg.vload_unpack(r, c + 512, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                        dt.float32,
                                        mask=fm,
                                    )
                                    r2 = reg.vcast(
                                        reg.vload_unpack(r, c + 1024, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                        dt.float32,
                                        mask=fm,
                                    )
                                    r3 = reg.vcast(
                                        reg.vload_unpack(r, c + 1536, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                        dt.float32,
                                        mask=fm,
                                    )
                                    m = reg.vmul(
                                        reg.vadd(reg.vadd(r0, r2, mask=fm), reg.vadd(r1, r3, mask=fm), mask=fm),
                                        q,
                                        mask=fm,
                                    )
                                    reg.vstore_pack(
                                        y_bf,
                                        c,
                                        reg.vcast(m, dt.bfloat16, mask=fm, rounding=RoundingMode.RN),
                                        fm,
                                        pack_mode=reg.PackMode.B32_TO_B16,
                                    )
                                reg.vmem_bar(mode="vst_vld")
                            vec_pipe_barrier(PIPE.ALL)
                            mem_copy(
                                from_tensor(aout, dt.bfloat16, make_layout((512,)), offset=(row * 5120 + col) * 2), y_bf
                            )
                            vec_pipe_barrier(PIPE.MTE3)

            if d.const_expr(greedy):
                onchip_rewind(reset_sync_id=False)
                if d.const_expr(early_greedy):
                    for ti in range_constexpr(4):
                        BlockSync("all_cube_to_vec", flag_id=LMHEAD_GREEDY_STRIPES[ti]).wait(PIPE.MTE2)
                        if aiv < rows * 8 and (aiv % 8) // 2 == ti:
                            _greedy_reduce(out, stats, aiv)
                else:
                    BlockSync("all_cube_to_vec", flag_id=LMHEAD_GREEDY_STRIPES[0]).wait(PIPE.MTE2)
                    if aiv < rows * 8:
                        _greedy_reduce(out, stats, aiv)

        if is_aic():
            set_mmad_direction("n")
            a = Buffer(MemLoc.L1, dt.bfloat16, make_layout((16, 5120)))
            b = RingBuffer(MemLoc.L1, dt.bfloat16, make_layout((128, 256)), depth=5)
            ax = RingBuffer(MemLoc.L0A, dt.bfloat16, make_layout((16, 128)), depth=2)
            bx = RingBuffer(MemLoc.L0B, dt.bfloat16, make_layout((128, 128)), depth=2)
            acc = Buffer(MemLoc.L0C, dt.float32, make_layout((16, 128)))

            # Concurrently prefetch first 4 weight blocks (256 KiB) while AIVs run collapse+norm.
            for p_pre in range_constexpr(4):
                block = core * 20 + p_pre
                src = from_tensor(w, dt.bfloat16, make_layout((32768,)), offset=block * 65536, data_format="nd")
                mem_copy(
                    from_tensor(b.next_write(), dt.bfloat16, make_layout((32768,)), data_format="nd"),
                    src,
                    options=copy_options(l2_cache_ctl=4),
                )

            s_norm.wait(PIPE.MTE2)
            mem_copy(a[:rows, None], norm_gm)

            # Each core owns a contiguous K reduction. Only the N tiles change owners.
            for ti in range_constexpr(waves):
                tile_id = ti * num_aic + core
                if d.const_expr(ti + 1 < waves or num_aic == 32) or tile_id < VOCAB_TILES:
                    col = tile_id * 128
                    y = from_tensor(acc, dt.float32, make_layout((16, 128)))
                    for p in d.range(16):
                        block = tile_id * 20 + (p + 4)
                        src = from_tensor(w, dt.bfloat16, make_layout((32768,)), offset=block * 65536, data_format="nd")
                        mem_copy(
                            from_tensor(b.next_write(), dt.bfloat16, make_layout((32768,)), data_format="nd"),
                            src,
                            options=copy_options(l2_cache_ctl=4),
                        )
                        weight = b.next_read()
                        for j in range_constexpr(2):
                            i = p * 2 + j
                            left, right = ax.next_write(), bx.next_write()
                            mem_copy(left, tile_slice(a, (16, 128), (0, i)))
                            mem_copy(right, tile_slice(weight, (128, 128), (0, j)))
                            y = matmul(y, left, right, init=(i == 0), unit_flag=dt.int32(2))
                    for p in range_constexpr(16, 20):
                        if d.const_expr(ti + 1 < waves):
                            next_tile = tile_id + num_aic
                            if d.const_expr(ti + 2 == waves and num_aic != 32):
                                # Keep the lookahead in bounds on cores without a final tile.
                                next_tile = next_tile if next_tile < VOCAB_TILES else dt.int64(0)
                            block = next_tile * 20 + (p - 16)
                            src = from_tensor(
                                w, dt.bfloat16, make_layout((32768,)), offset=block * 65536, data_format="nd"
                            )
                            mem_copy(
                                from_tensor(b.next_write(), dt.bfloat16, make_layout((32768,)), data_format="nd"),
                                src,
                                options=copy_options(l2_cache_ctl=4),
                            )
                        weight = b.next_read()
                        for j in range_constexpr(2):
                            i = p * 2 + j
                            left, right = ax.next_write(), bx.next_write()
                            mem_copy(left, tile_slice(a, (16, 128), (0, i)))
                            mem_copy(right, tile_slice(weight, (128, 128), (0, j)))
                            y = matmul(y, left, right, init=False, unit_flag=dt.int32(3 if i == 39 else 2))
                    if col + 128 <= 16160:
                        mem_copy(out[:rows, col : col + 128], y[:rows, None], options=copy_options(unit_flag=3))
                    else:
                        if col < 16160:
                            mem_copy(out[:rows, col : col + 32], y[:rows, :32], options=copy_options(unit_flag=3))
                if d.const_expr(greedy and early_greedy):
                    BlockSync("all_cube_to_vec", flag_id=LMHEAD_GREEDY_STRIPES[ti]).arrive(PIPE.FIXPIPE)
            if d.const_expr(greedy and not early_greedy):
                BlockSync("all_cube_to_vec", flag_id=LMHEAD_GREEDY_STRIPES[0]).arrive(PIPE.FIXPIPE)

    @host
    def launch(
        x: Tensor,
        res: Tensor,
        post: Tensor,
        comb: Tensor,
        pre: Tensor,
        gamma: Tensor,
        eps: dt.float32,
        w: Tensor,
        norm_gm: Tensor,
        rms_scr: Tensor,
        out: Tensor,
        stats: Tensor,
        a0: Tensor,
        a1: Tensor,
        a2: Tensor,
        o0: Tensor,
        o1: Tensor,
        o2: Tensor,
    ):
        _mix_post_norm_lmhead[num_aic](
            x, res, post, comb, pre, gamma, eps, w, norm_gm, rms_scr, out, stats, a0, a1, a2, o0, o1, o2
        )

    S = d.TensorSpec
    aux_in = S((rows, 4, 5120), dt.bfloat16) if has_aux else None
    aux_out = S((rows, 5120), dt.bfloat16) if has_aux else None
    stats_spec = S((96,), dt.float32) if greedy else None
    return d.compile(
        launch,
        S((rows, 5120), dt.bfloat16),
        S((rows, 4, 5120), dt.bfloat16),
        S((rows, 4), dt.float32),
        S((rows, 4, 4), dt.float32),
        S((rows, 4), dt.float32),
        S((5120,), dt.bfloat16),
        dt.float32,
        S((16384 * 5120,), dt.bfloat16),
        S((rows, 5120), dt.bfloat16),
        S((rows * 16 * 8,), dt.float32),
        S((rows, 16160), dt.bfloat16),
        stats_spec,
        aux_in,
        aux_in,
        aux_in,
        aux_out,
        aux_out,
        aux_out,
    )


def compile_mix_lmhead(
    rows: int, *, has_aux: bool = False, greedy: bool = False, grid: CoreGrid | None = None
) -> Callable[..., Any]:
    """Select a resident specialization before the first launch or graph capture."""
    if rows not in (5, 6) or (greedy and rows != 6):
        raise ValueError("Unsupported MIX LMHead specialization")
    selected = stream_grid(torch.npu.current_stream(), grid)
    if rows == 6 or not has_aux:
        name = f"mix_t{rows}" + ("_aux" if has_aux else "") + ("_greedy" if greedy else "")
        fn = program(name, selected)
        if fn is not None:
            return fn
    return _compile_mix_dsl(rows, has_aux, greedy, selected)


def run_tp8_mix_lmhead(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    pre: torch.Tensor,
    gamma: torch.Tensor,
    eps: float,
    weight: torch.Tensor,
    *,
    aux_inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    aux_outputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | list[torch.Tensor] | None = None,
    greedy: bool = False,
    grid: CoreGrid | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, list[torch.Tensor] | None]:
    """Run fused HcPost-Collapse + RMSNorm + BF16 LMHead (+ optional 3x aux means + greedy winners).

    Returns ``(logits_shard [rows, 16160], greedy_pairs [1, 96] | None, aux_means [3 x (rows, 5120)] | None)``.
    """
    rows = x.shape[0]
    if rows not in (5, 6):
        raise ValueError(f"MIX LMHead requires 5 draft or 6 target rows, got {rows}")
    if greedy and rows != 6:
        raise ValueError("Greedy winners fusion requires 6 target rows")
    has_aux = aux_inputs is not None
    check_device(x, residual, post, comb, pre, gamma, weight, *(aux_inputs or ()), *(aux_outputs or ()))
    check_tensor(x, (rows, 5120), torch.bfloat16)
    check_tensor(residual, (rows, 4, 5120), torch.bfloat16)
    check_tensor(post, (rows, 4), torch.float32)
    check_tensor(comb, (rows, 4, 4), torch.float32)
    check_tensor(pre, (rows, 4), torch.float32)
    check_tensor(gamma, (5120,), torch.bfloat16)
    check_tensor(weight, (16384 * 5120,), torch.bfloat16)
    if aux_inputs is not None:
        if len(aux_inputs) != 3:
            raise ValueError("Expected exactly 3 aux_hidden_states tensors")
        for t in aux_inputs:
            check_tensor(t, (rows, 4, 5120), torch.bfloat16)

    norm_gm = x.new_empty((rows, 5120))
    rms_scr = x.new_empty((rows * 16 * 8,), dtype=torch.float32)
    out = x.new_empty((rows, 16160))
    args: list[Any] = [x, residual, post, comb, pre, gamma, float(eps), weight, norm_gm, rms_scr, out]
    pairs = None
    if greedy:
        pairs = x.new_empty((1, 96), dtype=torch.float32)
        args.append(pairs.view(-1))
    aux_outs: list[torch.Tensor] | None = None
    if aux_inputs is not None:
        if aux_outputs is not None:
            if len(aux_outputs) != 3:
                raise ValueError("Expected exactly 3 aux_outputs tensors")
            for t in aux_outputs:
                check_tensor(t, (rows, 5120), torch.bfloat16)
            aux_outs = list(aux_outputs)
        else:
            aux_outs = [x.new_empty((rows, 5120)) for _ in range(3)]
        args.extend(aux_inputs)
        args.extend(aux_outs)

    fn = compile_mix_lmhead(rows, has_aux=has_aux, greedy=greedy, grid=grid)
    fn(*args)
    return out, pairs, aux_outs
