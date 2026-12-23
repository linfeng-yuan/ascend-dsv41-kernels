# SPDX-License-Identifier: Apache-2.0
"""BF16 LMHead and R22 greedy local winners on the same device launch."""

from collections.abc import Callable
from typing import Any

from .._internal.core_grid import VOCAB_TILES, CoreGrid
from .._internal.programs import device_program
from .._internal.sync_contract import LMHEAD_GREEDY_STRIPES


@device_program
def compile_greedy(grid: CoreGrid) -> Callable[..., Any]:
    """Compile one TP8 local BF16 [6,5120] projection with 48 FP32 winner pairs."""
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
    from cannbotdsl.lang.constexpr import range_constexpr
    from cannbotdsl.lang.vf import vf
    from cannbotdsl.ops import reg
    from cannbotdsl.ops.cube import set_mmad_direction
    from cannbotdsl.ops.matmul import matmul
    from cannbotdsl.ops.sync import vec_pipe_barrier
    from cannbotdsl.ring_buffer import RingBuffer
    from cannbotdsl.tensor import from_tensor, make_layout, tile_slice

    rows = 6
    num_aic = grid.num_aic
    waves = grid.vocab_waves

    @jit
    def _reduce(out, stats, aiv):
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
    def _head_stats(x: Tensor, w: Tensor, out: Tensor, stats: Tensor):
        core = dt.int64(get_block_idx())
        if is_aic():
            set_mmad_direction("n")
            a = Buffer(MemLoc.L1, dt.bfloat16, make_layout((16, 5120)))
            b = RingBuffer(MemLoc.L1, dt.bfloat16, make_layout((128, 256)), depth=5)
            ax = RingBuffer(MemLoc.L0A, dt.bfloat16, make_layout((16, 128)), depth=2)
            bx = RingBuffer(MemLoc.L0B, dt.bfloat16, make_layout((128, 128)), depth=2)
            acc = Buffer(MemLoc.L0C, dt.float32, make_layout((16, 128)))
            mem_copy(a[:rows, None], x)
            for ti in range_constexpr(waves):
                tile = ti * num_aic + core
                if d.const_expr(ti + 1 < waves or num_aic == 32) or tile < VOCAB_TILES:
                    col = tile * 128
                    y = from_tensor(acc, dt.float32, make_layout((16, 128)))
                    for p in d.range(20):
                        block = tile * 20 + p
                        src = from_tensor(w, dt.bfloat16, make_layout((32768,)), offset=block * 65536, data_format="nd")
                        mem_copy(
                            from_tensor(b.next_write(), dt.bfloat16, make_layout((32768,)), data_format="nd"),
                            src,
                            options=copy_options(l2_cache_ctl=4),
                        )
                        weight = b.next_read()
                        for j in d.range(2, unroll=2):
                            i = p * 2 + j
                            left, right = ax.next_write(), bx.next_write()
                            mem_copy(left, tile_slice(a, (16, 128), (0, i)))
                            mem_copy(right, tile_slice(weight, (128, 128), (0, j)))
                            y = matmul(y, left, right, init=(i == 0), unit_flag=dt.int32(3 if i == 39 else 2))
                    if col + 128 <= 16160:
                        mem_copy(out[:rows, col : col + 128], y[:rows, None], options=copy_options(unit_flag=3))
                    else:
                        if col < 16160:
                            mem_copy(out[:rows, col : col + 32], y[:rows, :32], options=copy_options(unit_flag=3))
                if d.const_expr(num_aic == 32):
                    d.BlockSync("all_cube_to_vec", flag_id=LMHEAD_GREEDY_STRIPES[ti]).arrive(PIPE.FIXPIPE)
            if d.const_expr(num_aic != 32):
                d.BlockSync("all_cube_to_vec", flag_id=LMHEAD_GREEDY_STRIPES[0]).arrive(PIPE.FIXPIPE)
        if is_aiv():
            aiv = core * 2 + dt.int64(get_subblock_id())
            if d.const_expr(num_aic == 32):
                for ti in range_constexpr(4):
                    d.BlockSync("all_cube_to_vec", flag_id=LMHEAD_GREEDY_STRIPES[ti]).wait(PIPE.MTE2)
                    if aiv < rows * 8 and (aiv % 8) // 2 == ti:
                        _reduce(out, stats, aiv)
            else:
                d.BlockSync("all_cube_to_vec", flag_id=LMHEAD_GREEDY_STRIPES[0]).wait(PIPE.MTE2)
                if aiv < rows * 8:
                    _reduce(out, stats, aiv)

    @host
    def launch(x: Tensor, w: Tensor, shard: Tensor, pairs: Tensor):
        _head_stats[num_aic](x, w, shard, pairs)

    return d.compile(
        launch,
        d.TensorSpec((6, 5120), dt.bfloat16),
        d.TensorSpec((16384 * 5120,), dt.bfloat16),
        d.TensorSpec((6, 16160), dt.bfloat16),
        d.TensorSpec((96,), dt.float32),
    )
