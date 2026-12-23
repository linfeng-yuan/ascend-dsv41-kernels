# SPDX-License-Identifier: Apache-2.0
"""Six-row MXFP8 draft projection and context linear."""

import torch

from .._internal.core_grid import CoreGrid, stream_grid
from .._internal.programs import device_program
from .._internal.sync_contract import STANDALONE_MXFP8_CONTEXT_READY


def compile_mxfp8_linear(width):
    return _compile_mxfp8_linear(width, stream_grid(torch.npu.current_stream()))


@device_program
def _compile_mxfp8_linear(width: int, grid: CoreGrid):
    """Keep the 60 logical quantization stripes independent of the resident grid."""
    from .._internal import ascendc

    aot = ascendc.program(f"mxfp8_lin_{width}", grid)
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
    tile = width // 10
    groups = tile // 32
    vf_iters = tile // 64
    steps = K // step
    group = step // 32

    @d.jit
    def quantize(x: Tensor, q: Tensor, scales: Tensor, core: dt.int64):
        col = core * tile
        saved = get_ctrl()
        set_ctrl(saved & ~((1 << 60) | (1 << 48)))
        src = Buffer(MemLoc.UB, dt.bfloat16, make_layout((tile,)))
        out = Buffer(MemLoc.UB, dt.float8_e4m3fn, make_layout((tile,)))
        sf = Buffer(MemLoc.UB, dt.uint8, make_layout((64,)))
        mem_copy(src, x[col : col + tile])
        vec_pipe_barrier(PIPE.ALL)
        inp = src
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
    def _quantize_main(x: Tensor, q: Tensor, sf: Tensor):
        quantize(x, q, sf, dt.int64(get_block_idx()))

    @host
    def main(x, q, sf):
        # Independent vector jobs, no rendezvous or persistent state.
        _quantize_main[60](x, q, sf)

    @kernel(schedmode=1)
    def _context_linear(x: Tensor, q: Tensor, sf: Tensor, w: Tensor, ws: Tensor, y: Tensor):
        block = dt.int64(get_block_idx())
        sub = get_subblock_id()
        ready = d.BlockSync("all_vec_to_cube", flag_id=STANDALONE_MXFP8_CONTEXT_READY)
        if is_aiv():
            idx = block * 2 + dt.int64(sub)
            if idx < 60:
                quantize(x, q, sf, idx)
            if d.const_expr(2 * blocks < 60):
                if idx + 2 * blocks < 60:
                    quantize(x, q, sf, idx + 2 * blocks)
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
            # All 60 activation tiles and paired scales must be visible.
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
    def launch(x, q, sf, w, ws, y):
        _context_linear[blocks](x, q, sf, w, ws, y)

    S = d.TensorSpec
    if width == 15360:
        return d.compile(
            main, S((m * width,), dt.bfloat16), S((m * width,), dt.float8_e4m3fn), S((m * width // 32,), dt.uint8)
        )
    assert width == K
    return d.compile(
        launch,
        S((m * K,), dt.bfloat16),
        S((m * K,), dt.float8_e4m3fn),
        S((m * scale,), dt.uint8),
        S((N * K,), dt.uint8),
        S((N * scale,), dt.uint8),
        S((m, N), dt.bfloat16),
    )


def run_mxfp8_odd_k_linear(
    x: torch.Tensor,
    weight: torch.Tensor | None = None,
    weight_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Quantize [6, 15360] or fuse [6, 5120] with the context projection.

    Context weights and scale views are contiguous expert-free ND rows
    [1536, 5120] FP8 and [1536, 80, 2] UINT8, respectively.
    """
    if x.ndim != 2 or x.shape[0] != 6 or x.dtype != torch.bfloat16 or not x.is_contiguous():
        raise ValueError("MXFP8 linear requires a contiguous six-row BF16 input")
    width = x.shape[1]
    if width not in (5120, 15360):
        raise ValueError("Unsupported draft projection width")
    q = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    scales = torch.empty((6, width // 64, 2), dtype=torch.uint8, device=x.device)
    program = compile_mxfp8_linear(width)
    if width == 15360:
        program(x.view(-1), q.view(-1), scales.view(-1))
        return q, scales, None
    if (
        weight is None
        or weight_scale is None
        or weight.shape != (1536, 5120)
        or weight_scale.shape != (1536, 80, 2)
        or weight.dtype != torch.float8_e4m3fn
        or weight_scale.dtype != torch.uint8
        or weight.device != x.device
        or weight_scale.device != x.device
        or not weight.is_contiguous()
        or not weight_scale.is_contiguous()
    ):
        raise ValueError("Provide context weight and scale in contiguous ND order")
    out = torch.empty((6, 1536), dtype=torch.bfloat16, device=x.device)
    program(x.view(-1), q.view(-1), scales.view(-1), weight.view(torch.uint8).view(-1), weight_scale.view(-1), out)
    return q, scales, out
