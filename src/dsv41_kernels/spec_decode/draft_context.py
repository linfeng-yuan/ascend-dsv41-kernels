# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Six-row context projection with optional fused TP8 FC and private gather."""

import torch

from .._internal.checks import check_device, check_tensor
from .._internal.core_grid import CoreGrid, stream_grid
from .._internal.programs import device_program
from .._internal.sync_contract import DRAFT_CTX_FC_DONE, DRAFT_CTX_QUANT_READY
from ..comm import UbMemWindowContext
from ..comm.config import TAGGED_GATHER_BASE, WINDOW_BYTES, WORLD_SIZE


@device_program
def _compile_fc_context(grid: CoreGrid):
    from .._internal import ascendc

    aot = ascendc.program("draft_fc_context", grid)
    if aot is not None:
        return aot
    from ..comm.ubmem_dsl import _tagged_gather_stripe

    step, col, base = 640, 32, TAGGED_GATHER_BASE
    rows, width, out_cols = 6, 15360, 640
    steps = width // step

    import cannbotdsl as d
    from cannbotdsl import (
        PIPE,
        Buffer,
        MemLoc,
        Tensor,
        copy_options,
        get_block_idx,
        get_ctrl,
        get_subblock_id,
        host,
        is_aic,
        is_aiv,
        kernel,
        mem_copy,
        set_ctrl,
    )
    from cannbotdsl import (
        dtypes as dt,
    )
    from cannbotdsl.lang import vf
    from cannbotdsl.ops import reg
    from cannbotdsl.ops.matmul import matmul
    from cannbotdsl.ops.sync import cube_pipe_barrier, vec_pipe_barrier
    from cannbotdsl.ring_buffer import RingBuffer
    from cannbotdsl.tensor import from_tensor, make_layout, tile_slice

    K, m, ctx_col, scale = 5120, 6, grid.context_columns, 160
    blocks, depth = grid.context_blocks, grid.context_l0b_depth
    from cannbotdsl.ops.reg.cast import RoundingMode

    tile = 1024
    tiles = 5120 // tile
    groups = tile // 32
    vf_iters = tile // 64
    ctx_steps = K // step
    group = step // 32

    @d.jit
    def quantize(x: Tensor, gamma: Tensor, yout: Tensor, eps: dt.float32, q: Tensor, scales: Tensor, core: dt.int64):
        col = core * tile
        saved = get_ctrl()
        set_ctrl(saved & ~((1 << 60) | (1 << 48)))
        # Every stripe reads the same row. Match CANN's 4096+1024 fold and FP32 inverse correction.
        row = core // tiles
        tcol = (core % tiles) * tile
        off = row * 5120
        src = Buffer(MemLoc.UB, dt.bfloat16, make_layout((5120,)))
        val = Buffer(MemLoc.UB, dt.bfloat16, make_layout((tile,)))
        g = Buffer(MemLoc.UB, dt.bfloat16, make_layout((tile,)))
        acc = Buffer(MemLoc.UB, dt.float32, make_layout((64,)))
        mem_copy(src, x[off : off + 5120])
        mem_copy(g, gamma[tcol : tcol + tile])
        vec_pipe_barrier(PIPE.ALL)
        with vf(mode="simd"):
            m = reg.full_mask()
            for j in d.range(0, 16, unroll=2):
                z0 = reg.vcast(
                    reg.vload_unpack(src, j * 64 + 0, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=m
                )
                z0 = reg.vmul(z0, z0, mask=m)
                v = reg.vcast(
                    reg.vload_unpack(src, j * 64 + 4096, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=m
                )
                v = reg.vmul(v, v, mask=m)
                z0 = reg.vadd(z0, v, mask=m)
                reg.vstore_first(acc, j, reg.vreduce_sum(z0, mask=m))
            for j in d.range(16, 64, unroll=2):
                z0 = reg.vcast(
                    reg.vload_unpack(src, j * 64 + 0, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=m
                )
                z0 = reg.vmul(z0, z0, mask=m)
                reg.vstore_first(acc, j, reg.vreduce_sum(z0, mask=m))
            reg.vmem_bar(mode="vst_vld")
            s = reg.vdup(reg.vreduce_sum(reg.vload(acc, 0), mask=m), mask=m)
            var = reg.vadds(reg.vmuls(s, dt.float32(0.0001953125), mask=m), eps, mask=m)
            one = reg.vdups(dt.float32(1.0), dtype=dt.float32)
            r = reg.vdiv(one, var, mask=m)
            y = reg.vsqrt(r, mask=m)
            adj = reg.vmul(reg.vmuls(var, dt.float32(-0.5), mask=m), y, mask=m)
            rs = reg.vmul(y, reg.vmula(reg.vdups(dt.float32(1.5), dtype=dt.float32), adj, y, mask=m), mask=m)
            err = reg.vmula(one, reg.vmuls(var, dt.float32(-1.0), mask=m), r, mask=m)
            rem = reg.vmula(r, reg.vmuls(rs, dt.float32(-1.0), mask=m), rs, mask=m)
            err = reg.vmula(err, var, rem, mask=m)
            rs = reg.vmula(rs, reg.vmul(err, rs, mask=m), reg.vdups(dt.float32(0.5), dtype=dt.float32), mask=m)
            rs = reg.vselect(
                reg.vdups(dt.float32(0.0), dtype=dt.float32),
                rs,
                cond_mask=reg.vgts(var, dt.float32(3.4028234663852886e38), mask=m),
            )
            for j in d.range(0, tile, 64, unroll=4):
                h = reg.vcast(
                    reg.vload_unpack(src, tcol + j, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=m
                )
                w = reg.vcast(reg.vload_unpack(g, j, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=m)
                p = reg.vmul(reg.vmul(h, rs, mask=m), w, mask=m)
                reg.vstore_pack(
                    val,
                    j,
                    reg.vcast(p, dt.bfloat16, mask=m, rounding=RoundingMode.RN),
                    m,
                    pack_mode=reg.PackMode.B32_TO_B16,
                )
            reg.vmem_bar(mode="vst_vld")
        vec_pipe_barrier(PIPE.ALL)
        # Publish the normalized state and quantize those same BF16 bytes.
        mem_copy(yout[col : col + tile], val)
        out = Buffer(MemLoc.UB, dt.float8_e4m3fn, make_layout((tile,)))
        sf = Buffer(MemLoc.UB, dt.uint8, make_layout((160,)))
        inp = val
        dest = out
        with vf(mode="simd"):
            fm = reg.full_mask()
            half, _ = reg.update_mask(32, elem_bits=32)
            lane = reg.varange(dt.uint32(0), dt.uint32)
            hi = reg.vadds(
                reg.vbitwise_and(lane, reg.vdups(dt.uint32(31), dtype=dt.uint32), mask=fm), dt.uint32(32), mask=fm
            )
            z = reg.vdups(dt.uint32(0), dtype=dt.uint32)
            e8 = reg.vdups(dt.uint32(8), dtype=dt.uint32)
            e254 = reg.vdups(dt.uint32(254), dtype=dt.uint32)
            e255 = reg.vdups(dt.uint32(255), dtype=dt.uint32)
            for j in d.range(vf_iters, unroll=2):
                val = reg.vcast(
                    reg.vload_unpack(inp, j * 64, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=fm
                )
                exp = reg.vbitwise_and(reg.vshr(reg.vreinterpret(val, dt.uint32), 23, mask=fm), e255, mask=fm)
                lo_max = reg.vdup(reg.vreduce_max(exp, mask=half), mask=fm)
                hi_max = reg.vdup(reg.vreduce_max(reg.vgather_reg(exp, hi), mask=half), mask=fm)
                peak = reg.vselect(lo_max, hi_max, cond_mask=half)
                code = reg.vsub(reg.vmax(peak, e8, mask=fm), e8, mask=fm)
                special = reg.veqs(peak, dt.uint32(255), mask=fm)
                code = reg.vselect(e255, code, cond_mask=special)
                rev = reg.vsub(e254, code, mask=fm)
                inv = reg.vshl(reg.vselect(z, rev, cond_mask=reg.veqs(code, dt.uint32(0), mask=fm)), 23, mask=fm)
                scaled = reg.vmul(val, reg.vreinterpret(inv, dt.float32), mask=fm)
                scaled = reg.vselect(reg.vreinterpret(z, dt.float32), scaled, cond_mask=special)
                bits = reg.vcast(scaled, dt.float8_e4m3fn, mask=fm, saturate=True)
                reg.vstore_pack(dest, j * 64, bits, fm, pack_mode=reg.PackMode.B32_TO_B8)
                idx = j * 2
                reg.vstore_first(sf, idx, reg.vreinterpret_lanes(code, dt.uint8))
                reg.vstore_first(sf, idx + 1, reg.vreinterpret_lanes(reg.vgather_reg(code, hi), dt.uint8))
            reg.vmem_bar(mode="vst_vld")
        vec_pipe_barrier(PIPE.ALL)
        mem_copy(q[col : col + tile], out)
        mem_copy(scales[core * groups : core * groups + groups], sf[:groups])
        vec_pipe_barrier(PIPE.MTE3)
        set_ctrl(saved)

    @d.jit
    def context_body(
        x: Tensor,
        gamma: Tensor,
        yout: Tensor,
        eps: dt.float32,
        q: Tensor,
        sf: Tensor,
        bx: Tensor,
        sb: Tensor,
        y: Tensor,
    ):
        block = dt.int64(get_block_idx())
        sub = get_subblock_id()
        ready = d.BlockSync("all_vec_to_cube", flag_id=DRAFT_CTX_QUANT_READY)
        if is_aiv():
            idx = block * 2 + dt.int64(sub)
            if idx < 30:
                quantize(x, gamma, yout, eps, q, sf, idx)
            vec_pipe_barrier(PIPE.ALL)
            ready.arrive(PIPE.MTE3)
        if is_aic():
            # The projection stripe is already in L1.
            ax = Buffer(MemLoc.L1, dt.float8_e4m3fn, make_layout((16, K)))
            sa = Buffer(MemLoc.L1, dt.float8_e8m0, make_layout((scale, 16)))
            aq = RingBuffer(MemLoc.L0A, dt.float8_e4m3fn, make_layout((16, step)), depth=2)
            bq = RingBuffer(MemLoc.L0B, dt.float8_e4m3fn, make_layout((ctx_col, step)), depth=depth)
            acc = Buffer(MemLoc.L0C, dt.float32, make_layout((16, ctx_col)))
            # All 30 activation tiles and paired scales must be visible.
            ready.wait(PIPE.MTE2)
            mem_copy(ax[:m, None], q.reshape(m, K))
            mem_copy(sa.permute(1, 0)[:m, None], sf.view(dtype=dt.float8_e8m0).reshape(m, scale))
            value = from_tensor(acc, dt.float32, make_layout((16, ctx_col)))
            for i in d.range(ctx_steps, unroll=ctx_steps):
                a, b = aq.next_write(), bq.next_write()
                mem_copy(
                    a,
                    tile_slice(ax, (16, step), (0, i)),
                    options=copy_options(mx_scale=tile_slice(sa.permute(1, 0), (16, group), (0, i))),
                )
                mem_copy(
                    b,
                    tile_slice(bx, (ctx_col, step), (0, i)),
                    options=copy_options(mx_scale=tile_slice(sb, (group, ctx_col), (i, 0))),
                )
                value = matmul(
                    value, a, b, init=(i == 0), mx_mode=True, unit_flag=dt.int32(3 if i == ctx_steps - 1 else 2)
                )
            mem_copy(tile_slice(y, (m, ctx_col), (0, block)), value[:m, None], options=copy_options(unit_flag=3))

    @kernel(schedmode=1)
    def _opt69_fc_ag(
        q: Tensor,
        scales: Tensor,
        w: Tensor,
        ws: Tensor,
        out: Tensor,
        dst: Tensor,
        inbox: Tensor,
        rank: dt.uint64,
        gamma: Tensor,
        norm: Tensor,
        eps: dt.float32,
        cq: Tensor,
        cs: Tensor,
        cw: Tensor,
        cws: Tensor,
        kv: Tensor,
    ):
        n = dt.int64(get_block_idx())
        ready = d.BlockSync("all_cube_to_vec", flag_id=DRAFT_CTX_FC_DONE)
        if d.is_aic():
            if n < out_cols // col:
                a1 = Buffer(MemLoc.L1, dt.float8_e4m3fn, make_layout((16, width)))
                b1 = RingBuffer(MemLoc.L1, dt.float8_e4m3fn, make_layout((col, step)), depth=4)
                s1 = Buffer(MemLoc.L1, dt.float8_e8m0, make_layout((width // 32, 16)))
                sb = Buffer(MemLoc.L1, dt.float8_e8m0, make_layout((width // 32, col)))
                a0 = RingBuffer(MemLoc.L0A, dt.float8_e4m3fn, make_layout((16, step)), depth=2)
                b0 = RingBuffer(MemLoc.L0B, dt.float8_e4m3fn, make_layout((col, step)), depth=2)
                c = Buffer(MemLoc.L0C, dt.float32, make_layout((16, col)))
                acc = from_tensor(c, dt.float32, make_layout((16, col)))
                mem_copy(a1[:rows, None], q)
                mem_copy(s1.permute(1, 0)[:rows, None], scales.view(dtype=dt.float8_e8m0))
                mem_copy(sb.permute(1, 0), tile_slice(ws.view(dtype=dt.float8_e8m0), (col, width // 32), (n, 0)))
                for k in d.range(steps):
                    weight = from_tensor(
                        w, dt.uint8, make_layout((col * step,)), offset=(n * steps + k) * col * step, data_format="nd"
                    )
                    weight_dst = from_tensor(b1.next_write(), dt.uint8, make_layout((col * step,)), data_format="nd")
                    mem_copy(weight_dst, weight, options=copy_options(l2_cache_ctl=4))
                    at, bt = a0.next_write(), b0.next_write()
                    mem_copy(
                        at,
                        tile_slice(a1, (16, step), (0, k)),
                        options=copy_options(mx_scale=tile_slice(s1.permute(1, 0), (16, group), (0, k))),
                    )
                    mem_copy(bt, b1.next_read(), options=copy_options(mx_scale=tile_slice(sb, (group, col), (k, 0))))
                    acc = matmul(
                        acc, at, bt, init=(k == 0), mx_mode=True, unit_flag=dt.int32(3 if k == steps - 1 else 2)
                    )
                mem_copy(tile_slice(out, (rows, col), (0, n)), acc[:rows, None], options=copy_options(unit_flag=3))
            ready.arrive(PIPE.FIXPIPE)
        if d.is_aiv():
            ready.wait(PIPE.MTE2)
            aiv = n * 2 + dt.int64(d.get_subblock_id())
            if aiv < 6 * WORLD_SIZE:
                _tagged_gather_stripe(out.reshape(6 * 640), dst, inbox, rank, 6, 640, base, True, aiv)
        cube_pipe_barrier(PIPE.ALL)
        vec_pipe_barrier(PIPE.ALL)
        d.onchip_rewind(reset_sync_id=False)
        bx = Buffer(MemLoc.L1, dt.float8_e4m3fn, make_layout((ctx_col, K)))
        sb = Buffer(MemLoc.L1, dt.float8_e8m0, make_layout((scale, ctx_col)))
        if d.is_aic():
            src = from_tensor(cw, dt.float8_e4m3fn, make_layout((ctx_col, K)), offset=n * ctx_col * K, data_format="nd")
            mem_copy(bx, src, options=copy_options(l2_cache_ctl=4))
            srow = from_tensor(
                cws, dt.float8_e8m0, make_layout((ctx_col, scale)), offset=n * ctx_col * scale, data_format="nd"
            )
            mem_copy(sb.permute(1, 0), srow, options=copy_options(l2_cache_ctl=4))
        d.global_sync_all()
        context_body(dst, gamma, norm, eps, cq, cs, bx, sb, kv)

    @host
    def launch(q, scales, w, ws, out, dst, inbox, rank, gamma, norm, eps, cq, cs, cw, cws, kv):
        _opt69_fc_ag[blocks](q, scales, w, ws, out, dst, inbox, rank, gamma, norm, eps, cq, cs, cw, cws, kv)

    S = d.TensorSpec
    return d.compile(
        launch,
        S((rows, width), dt.float8_e4m3fn),
        S((rows, width // 32), dt.uint8),
        S((out_cols * width,), dt.uint8),
        S((out_cols, width // 32), dt.uint8),
        S((rows, out_cols), dt.bfloat16),
        S((WORLD_SIZE * rows * out_cols,), dt.bfloat16),
        S((WINDOW_BYTES,), dt.uint8),
        dt.uint64,
        S((5120,), dt.bfloat16),
        S((30720,), dt.bfloat16),
        dt.float32,
        S((30720,), dt.float8_e4m3fn),
        S((960,), dt.uint8),
        S((1536 * 5120,), dt.uint8),
        S((1536 * 160,), dt.uint8),
        S((6, 1536), dt.bfloat16),
    )


@device_program
def _compile_m10_context(grid: CoreGrid):
    """Normalize the six context rows and project their KV in one mixed kernel."""
    from .._internal import ascendc

    aot = ascendc.program("draft_m10_context", grid)
    if aot is not None:
        return aot
    step = 640
    import cannbotdsl as d
    from cannbotdsl import (
        PIPE,
        Buffer,
        MemLoc,
        Tensor,
        copy_options,
        get_block_idx,
        get_ctrl,
        get_subblock_id,
        host,
        is_aic,
        is_aiv,
        kernel,
        mem_copy,
        set_ctrl,
    )
    from cannbotdsl import (
        dtypes as dt,
    )
    from cannbotdsl.lang import vf
    from cannbotdsl.ops import reg
    from cannbotdsl.ops.matmul import matmul
    from cannbotdsl.ops.sync import vec_pipe_barrier
    from cannbotdsl.ring_buffer import RingBuffer
    from cannbotdsl.tensor import from_tensor, make_layout, tile_slice

    K, N, m, col, scale = 5120, 1536, 6, grid.context_columns, 160
    blocks, depth = grid.context_blocks, grid.context_l0b_depth
    from cannbotdsl.ops.reg.cast import RoundingMode

    tile = 1024
    tiles = 5120 // tile
    groups = tile // 32
    vf_iters = tile // 64
    steps = K // step
    group = step // 32

    @d.jit
    def quantize(x: Tensor, gamma: Tensor, yout: Tensor, eps: dt.float32, q: Tensor, scales: Tensor, core: dt.int64):
        col = core * tile
        saved = get_ctrl()
        set_ctrl(saved & ~((1 << 60) | (1 << 48)))
        # Every stripe reads the same row. Match CANN's 4096+1024 fold and FP32 inverse correction.
        row = core // tiles
        tcol = (core % tiles) * tile
        off = row * 5120
        src = Buffer(MemLoc.UB, dt.bfloat16, make_layout((5120,)))
        val = Buffer(MemLoc.UB, dt.bfloat16, make_layout((tile,)))
        g = Buffer(MemLoc.UB, dt.bfloat16, make_layout((tile,)))
        acc = Buffer(MemLoc.UB, dt.float32, make_layout((64,)))
        mem_copy(src, x[off : off + 5120])
        mem_copy(g, gamma[tcol : tcol + tile])
        vec_pipe_barrier(PIPE.ALL)
        with vf(mode="simd"):
            m = reg.full_mask()
            for j in d.range(0, 16, unroll=2):
                z0 = reg.vcast(
                    reg.vload_unpack(src, j * 64 + 0, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=m
                )
                z0 = reg.vmul(z0, z0, mask=m)
                v = reg.vcast(
                    reg.vload_unpack(src, j * 64 + 4096, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=m
                )
                v = reg.vmul(v, v, mask=m)
                z0 = reg.vadd(z0, v, mask=m)
                reg.vstore_first(acc, j, reg.vreduce_sum(z0, mask=m))
            for j in d.range(16, 64, unroll=2):
                z0 = reg.vcast(
                    reg.vload_unpack(src, j * 64 + 0, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=m
                )
                z0 = reg.vmul(z0, z0, mask=m)
                reg.vstore_first(acc, j, reg.vreduce_sum(z0, mask=m))
            reg.vmem_bar(mode="vst_vld")
            s = reg.vdup(reg.vreduce_sum(reg.vload(acc, 0), mask=m), mask=m)
            var = reg.vadds(reg.vmuls(s, dt.float32(0.0001953125), mask=m), eps, mask=m)
            one = reg.vdups(dt.float32(1.0), dtype=dt.float32)
            r = reg.vdiv(one, var, mask=m)
            y = reg.vsqrt(r, mask=m)
            adj = reg.vmul(reg.vmuls(var, dt.float32(-0.5), mask=m), y, mask=m)
            rs = reg.vmul(y, reg.vmula(reg.vdups(dt.float32(1.5), dtype=dt.float32), adj, y, mask=m), mask=m)
            err = reg.vmula(one, reg.vmuls(var, dt.float32(-1.0), mask=m), r, mask=m)
            rem = reg.vmula(r, reg.vmuls(rs, dt.float32(-1.0), mask=m), rs, mask=m)
            err = reg.vmula(err, var, rem, mask=m)
            rs = reg.vmula(rs, reg.vmul(err, rs, mask=m), reg.vdups(dt.float32(0.5), dtype=dt.float32), mask=m)
            rs = reg.vselect(
                reg.vdups(dt.float32(0.0), dtype=dt.float32),
                rs,
                cond_mask=reg.vgts(var, dt.float32(3.4028234663852886e38), mask=m),
            )
            for j in d.range(0, tile, 64, unroll=4):
                h = reg.vcast(
                    reg.vload_unpack(src, tcol + j, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=m
                )
                w = reg.vcast(reg.vload_unpack(g, j, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=m)
                p = reg.vmul(reg.vmul(h, rs, mask=m), w, mask=m)
                reg.vstore_pack(
                    val,
                    j,
                    reg.vcast(p, dt.bfloat16, mask=m, rounding=RoundingMode.RN),
                    m,
                    pack_mode=reg.PackMode.B32_TO_B16,
                )
            reg.vmem_bar(mode="vst_vld")
        vec_pipe_barrier(PIPE.ALL)
        # Publish the normalized state and quantize those same BF16 bytes.
        mem_copy(yout[col : col + tile], val)
        out = Buffer(MemLoc.UB, dt.float8_e4m3fn, make_layout((tile,)))
        sf = Buffer(MemLoc.UB, dt.uint8, make_layout((160,)))
        inp = val
        dest = out
        with vf(mode="simd"):
            fm = reg.full_mask()
            half, _ = reg.update_mask(32, elem_bits=32)
            lane = reg.varange(dt.uint32(0), dt.uint32)
            hi = reg.vadds(
                reg.vbitwise_and(lane, reg.vdups(dt.uint32(31), dtype=dt.uint32), mask=fm), dt.uint32(32), mask=fm
            )
            z = reg.vdups(dt.uint32(0), dtype=dt.uint32)
            e8 = reg.vdups(dt.uint32(8), dtype=dt.uint32)
            e254 = reg.vdups(dt.uint32(254), dtype=dt.uint32)
            e255 = reg.vdups(dt.uint32(255), dtype=dt.uint32)
            for j in d.range(vf_iters, unroll=2):
                val = reg.vcast(
                    reg.vload_unpack(inp, j * 64, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=fm
                )
                exp = reg.vbitwise_and(reg.vshr(reg.vreinterpret(val, dt.uint32), 23, mask=fm), e255, mask=fm)
                lo_max = reg.vdup(reg.vreduce_max(exp, mask=half), mask=fm)
                hi_max = reg.vdup(reg.vreduce_max(reg.vgather_reg(exp, hi), mask=half), mask=fm)
                peak = reg.vselect(lo_max, hi_max, cond_mask=half)
                code = reg.vsub(reg.vmax(peak, e8, mask=fm), e8, mask=fm)
                special = reg.veqs(peak, dt.uint32(255), mask=fm)
                code = reg.vselect(e255, code, cond_mask=special)
                rev = reg.vsub(e254, code, mask=fm)
                inv = reg.vshl(reg.vselect(z, rev, cond_mask=reg.veqs(code, dt.uint32(0), mask=fm)), 23, mask=fm)
                scaled = reg.vmul(val, reg.vreinterpret(inv, dt.float32), mask=fm)
                scaled = reg.vselect(reg.vreinterpret(z, dt.float32), scaled, cond_mask=special)
                bits = reg.vcast(scaled, dt.float8_e4m3fn, mask=fm, saturate=True)
                reg.vstore_pack(dest, j * 64, bits, fm, pack_mode=reg.PackMode.B32_TO_B8)
                idx = j * 2
                reg.vstore_first(sf, idx, reg.vreinterpret_lanes(code, dt.uint8))
                reg.vstore_first(sf, idx + 1, reg.vreinterpret_lanes(reg.vgather_reg(code, hi), dt.uint8))
            reg.vmem_bar(mode="vst_vld")
        vec_pipe_barrier(PIPE.ALL)
        mem_copy(q[col : col + tile], out)
        mem_copy(scales[core * groups : core * groups + groups], sf[:groups])
        vec_pipe_barrier(PIPE.MTE3)
        set_ctrl(saved)

    @kernel(schedmode=1)
    def _m10_context(
        x: Tensor, gamma: Tensor, yout: Tensor, eps: dt.float32, q: Tensor, sf: Tensor, w: Tensor, ws: Tensor, y: Tensor
    ):
        block = dt.int64(get_block_idx())
        sub = get_subblock_id()
        ready = d.BlockSync("all_vec_to_cube", flag_id=DRAFT_CTX_QUANT_READY)
        if is_aiv():
            idx = block * 2 + dt.int64(sub)
            if idx < 30:
                quantize(x, gamma, yout, eps, q, sf, idx)
            vec_pipe_barrier(PIPE.ALL)
            ready.arrive(PIPE.MTE3)
        if is_aic():
            # While the vector cores compute MX, transfer the full output
            # stripe from the original ND checkpoint view and organize it in L1.
            ax = Buffer(MemLoc.L1, dt.float8_e4m3fn, make_layout((16, K)))
            sa = Buffer(MemLoc.L1, dt.float8_e8m0, make_layout((scale, 16)))
            bx = Buffer(MemLoc.L1, dt.float8_e4m3fn, make_layout((col, K)))
            sb = Buffer(MemLoc.L1, dt.float8_e8m0, make_layout((scale, col)))
            aq = RingBuffer(MemLoc.L0A, dt.float8_e4m3fn, make_layout((16, step)), depth=2)
            bq = RingBuffer(MemLoc.L0B, dt.float8_e4m3fn, make_layout((col, step)), depth=depth)
            acc = Buffer(MemLoc.L0C, dt.float32, make_layout((16, col)))
            src = from_tensor(w, dt.float8_e4m3fn, make_layout((col, K)), offset=block * col * K, data_format="nd")
            mem_copy(bx, src, options=copy_options(l2_cache_ctl=4))
            srow = from_tensor(
                ws, dt.float8_e8m0, make_layout((col, scale)), offset=block * col * scale, data_format="nd"
            )
            mem_copy(sb.permute(1, 0), srow, options=copy_options(l2_cache_ctl=4))
            # All 30 activation tiles and paired scales must be visible.
            ready.wait(PIPE.MTE2)
            mem_copy(ax[:m, None], q.reshape(m, K))
            mem_copy(sa.permute(1, 0)[:m, None], sf.view(dtype=dt.float8_e8m0).reshape(m, scale))
            value = from_tensor(acc, dt.float32, make_layout((16, col)))
            for i in d.range(steps, unroll=steps):
                a, b = aq.next_write(), bq.next_write()
                mem_copy(
                    a,
                    tile_slice(ax, (16, step), (0, i)),
                    options=copy_options(mx_scale=tile_slice(sa.permute(1, 0), (16, group), (0, i))),
                )
                mem_copy(
                    b,
                    tile_slice(bx, (col, step), (0, i)),
                    options=copy_options(mx_scale=tile_slice(sb, (group, col), (i, 0))),
                )
                value = matmul(value, a, b, init=(i == 0), mx_mode=True, unit_flag=dt.int32(3 if i == steps - 1 else 2))
            mem_copy(tile_slice(y, (m, col), (0, block)), value[:m, None], options=copy_options(unit_flag=3))

    @host
    def launch(x, gamma, yout, eps: dt.float32, q, sf, w, ws, y):
        _m10_context[blocks](x, gamma, yout, eps, q, sf, w, ws, y)

    S = d.TensorSpec
    return d.compile(
        launch,
        S((m * K,), dt.bfloat16),
        S((K,), dt.bfloat16),
        S((m * K,), dt.bfloat16),
        dt.float32,
        S((m * K,), dt.float8_e4m3fn),
        S((m * scale,), dt.uint8),
        S((N * K,), dt.uint8),
        S((N * scale,), dt.uint8),
        S((m, N), dt.bfloat16),
    )


def pack_draft_fc(weight: torch.Tensor) -> torch.Tensor:
    """Pack local [640,15360] E4M3 ND rows into the FC kernel's K-tiled order."""
    check_tensor(weight, (640, 15360), torch.float8_e4m3fn)
    if weight.device.type == "npu" and torch.npu.is_current_stream_capturing():
        raise RuntimeError("Pack context weights before capture")
    return weight.view(torch.uint8).view(20, 32, 24, 20, 32).permute(0, 2, 3, 1, 4).contiguous().view(-1)


def run_draft_context_fused(
    x: torch.Tensor,
    gamma: torch.Tensor,
    weight: torch.Tensor,
    weight_scales: torch.Tensor,
    normalized: torch.Tensor,
    kv: torch.Tensor,
    *,
    eps: float = 1e-20,
    fc_packed: torch.Tensor | None = None,
    fc_scales: torch.Tensor | None = None,
    ubmem_ctx: UbMemWindowContext | None = None,
) -> None:
    """Write normalized [6,5120] and three KV heads [6,1536] to BF16 output buffers.

    For local context, pass six 5120-wide BF16 rows. The fused TP8 variant
    uses 15360-wide rows, prepacked FC weights and the private tagged inbox.
    Both consume contiguous ND [1536,5120] MX weights and E8M0 scale bytes.
    """
    check_device(x, gamma, weight, weight_scales, normalized, kv, fc_packed, fc_scales)
    check_tensor(gamma, (5120,), torch.bfloat16)
    check_tensor(weight, (1536, 5120), torch.float8_e4m3fn)
    check_tensor(weight_scales.view(1536, 160), (1536, 160), torch.uint8)
    check_tensor(normalized, (6, 5120), torch.bfloat16)
    check_tensor(kv, (6, 1536), torch.bfloat16)
    grid = stream_grid(torch.npu.current_stream(x.device))
    cw = weight.view(torch.uint8).view(-1)
    cws = weight_scales.view(-1)
    cq = x.new_empty((30720,), dtype=torch.float8_e4m3fn)
    cs = x.new_empty((960,), dtype=torch.uint8)
    if fc_packed is None and fc_scales is None and ubmem_ctx is None:
        check_tensor(x, (6, 5120), torch.bfloat16)
        _compile_m10_context(grid)(x.view(-1), gamma, normalized.view(-1), eps, cq, cs, cw, cws, kv)
        return
    if fc_packed is None or fc_scales is None or ubmem_ctx is None:
        raise ValueError("Fused context requires FC weights, scales and TP8 context together")
    from ..moe.mxfp8_linear import run_mxfp8_odd_k_linear

    check_tensor(x, (6, 15360), torch.bfloat16)
    check_tensor(fc_packed, (640 * 15360,), torch.uint8)
    check_tensor(fc_scales.view(640, 480), (640, 480), torch.uint8)
    inbox = ubmem_ctx.private_window()
    program = _compile_fc_context(grid)
    q, sf, _ = run_mxfp8_odd_k_linear(x)
    part = x.new_empty((6, 640))
    agg = x.new_empty((30720,))
    ubmem_ctx.prepare_launch(x, aic=grid.context_blocks, aiv=2 * grid.context_blocks)
    program(
        q,
        sf.view(6, 480),
        fc_packed,
        fc_scales.view(640, 480),
        part,
        agg,
        inbox,
        ubmem_ctx.rank,
        gamma,
        normalized.view(-1),
        eps,
        cq,
        cs,
        cw,
        cws,
        kv,
    )
