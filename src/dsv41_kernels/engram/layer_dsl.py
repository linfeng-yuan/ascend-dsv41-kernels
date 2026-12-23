# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Six-row Engram projection and HC post with explicit weight storage."""

import torch

from .._internal.checks import check_device, check_tensor
from .._internal.programs import device_program
from ..comm import UbMemWindowContext


@device_program
def _compile_engram_post_mx():
    """Form native HcPost and WKV MX inputs on disjoint AIVs."""
    from .._internal import ascendc

    aot = ascendc.program("engram_post_mx")
    if aot is not None:
        return aot
    import cannbotdsl as d
    from cannbotdsl import (
        PIPE,
        Buffer,
        MemLoc,
        Tensor,
        get_block_idx,
        get_ctrl,
        host,
        kernel,
        mem_copy,
        set_ctrl,
    )
    from cannbotdsl import (
        dtypes as dt,
    )
    from cannbotdsl.lang import vf
    from cannbotdsl.ops import reg
    from cannbotdsl.ops.reg.cast import RoundingMode
    from cannbotdsl.ops.sync import vec_pipe_barrier
    from cannbotdsl.tensor import from_tensor, make_layout

    @kernel(schedmode=1)
    def _post_mx(
        x: Tensor, res: Tensor, post: Tensor, comb: Tensor, rows: Tensor, hidden: Tensor, q: Tensor, sf: Tensor
    ):
        core = dt.int64(get_block_idx())
        if core < 24:
            row = core // 4
            col = core % 4 * 1280
            old = Buffer(MemLoc.UB, dt.bfloat16, make_layout((4, 1280)))
            ff = Buffer(MemLoc.UB, dt.bfloat16, make_layout((1280,)))
            out = Buffer(MemLoc.UB, dt.bfloat16, make_layout((4, 1280)))
            mix = Buffer(MemLoc.UB, dt.float32, make_layout((16,)))
            additive = Buffer(MemLoc.UB, dt.float32, make_layout((8,)))
            mem_copy(old, res.reshape(24, 5120)[row * 4 : row * 4 + 4, col : col + 1280])
            mem_copy(ff, from_tensor(x, dt.bfloat16, make_layout((1280,)), offset=(row * 5120 + col) * 2))
            mem_copy(mix, from_tensor(comb, dt.float32, make_layout((16,)), offset=row * 64))
            mem_copy(additive[:4], from_tensor(post, dt.float32, make_layout((4,)), offset=row * 16))
            vec_pipe_barrier(PIPE.ALL)
            r = old.reshape(5120)
            dest_h = out.reshape(5120)
            with vf(mode="simd"):
                fm = reg.full_mask()
                for c in d.range(0, 1280, 64, unroll=2):
                    r0 = reg.vcast(
                        reg.vload_unpack(r, c + 0, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=fm
                    )
                    r1 = reg.vcast(
                        reg.vload_unpack(r, c + 1280, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=fm
                    )
                    r2 = reg.vcast(
                        reg.vload_unpack(r, c + 2560, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=fm
                    )
                    r3 = reg.vcast(
                        reg.vload_unpack(r, c + 3840, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=fm
                    )
                    add = reg.vcast(reg.vload_unpack(ff, c, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=fm)
                    h0 = reg.vmul(r0, reg.vload_broadcast(mix, 0), mask=fm)
                    h0 = reg.vmula(h0, r3, reg.vload_broadcast(mix, 12), mask=fm)
                    h0 = reg.vmula(h0, r1, reg.vload_broadcast(mix, 4), mask=fm)
                    h0 = reg.vmula(h0, r2, reg.vload_broadcast(mix, 8), mask=fm)
                    h0 = reg.vmula(h0, add, reg.vload_broadcast(additive, 0), mask=fm)
                    bf0 = reg.vcast(h0, dt.bfloat16, mask=fm, rounding=RoundingMode.RN)
                    reg.vstore_pack(dest_h, c + 0, bf0, fm, pack_mode=reg.PackMode.B32_TO_B16)
                    h1 = reg.vmul(r0, reg.vload_broadcast(mix, 1), mask=fm)
                    h1 = reg.vmula(h1, r3, reg.vload_broadcast(mix, 13), mask=fm)
                    h1 = reg.vmula(h1, r1, reg.vload_broadcast(mix, 5), mask=fm)
                    h1 = reg.vmula(h1, r2, reg.vload_broadcast(mix, 9), mask=fm)
                    h1 = reg.vmula(h1, add, reg.vload_broadcast(additive, 1), mask=fm)
                    bf1 = reg.vcast(h1, dt.bfloat16, mask=fm, rounding=RoundingMode.RN)
                    reg.vstore_pack(dest_h, c + 1280, bf1, fm, pack_mode=reg.PackMode.B32_TO_B16)
                    h2 = reg.vmul(r0, reg.vload_broadcast(mix, 2), mask=fm)
                    h2 = reg.vmula(h2, r3, reg.vload_broadcast(mix, 14), mask=fm)
                    h2 = reg.vmula(h2, r1, reg.vload_broadcast(mix, 6), mask=fm)
                    h2 = reg.vmula(h2, r2, reg.vload_broadcast(mix, 10), mask=fm)
                    h2 = reg.vmula(h2, add, reg.vload_broadcast(additive, 2), mask=fm)
                    bf2 = reg.vcast(h2, dt.bfloat16, mask=fm, rounding=RoundingMode.RN)
                    reg.vstore_pack(dest_h, c + 2560, bf2, fm, pack_mode=reg.PackMode.B32_TO_B16)
                    h3 = reg.vmul(r0, reg.vload_broadcast(mix, 3), mask=fm)
                    h3 = reg.vmula(h3, r3, reg.vload_broadcast(mix, 15), mask=fm)
                    h3 = reg.vmula(h3, r1, reg.vload_broadcast(mix, 7), mask=fm)
                    h3 = reg.vmula(h3, r2, reg.vload_broadcast(mix, 11), mask=fm)
                    h3 = reg.vmula(h3, add, reg.vload_broadcast(additive, 3), mask=fm)
                    bf3 = reg.vcast(h3, dt.bfloat16, mask=fm, rounding=RoundingMode.RN)
                    reg.vstore_pack(dest_h, c + 3840, bf3, fm, pack_mode=reg.PackMode.B32_TO_B16)
                reg.vmem_bar(mode="vst_vld")
            vec_pipe_barrier(PIPE.ALL)
            mem_copy(hidden.reshape(24, 5120)[row * 4 : row * 4 + 4, col : col + 1280], out)
            vec_pipe_barrier(PIPE.MTE3)
        else:
            idx_core = core - 24
            saved = get_ctrl()
            set_ctrl(saved & ~((1 << 60) | (1 << 48)))
            inp = Buffer(MemLoc.UB, dt.bfloat16, make_layout((1024,)))
            dest = Buffer(MemLoc.UB, dt.float8_e4m3fn, make_layout((1024,)))
            sf_local = Buffer(MemLoc.UB, dt.uint8, make_layout((32,)))
            mem_copy(inp, from_tensor(rows, dt.bfloat16, make_layout((1024,)), offset=idx_core * 2048))
            vec_pipe_barrier(PIPE.ALL)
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
                for j in d.range(16, unroll=2):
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
                    reg.vstore_first(sf_local, idx, reg.vreinterpret_lanes(code, dt.uint8))
                    reg.vstore_first(sf_local, idx + 1, reg.vreinterpret_lanes(reg.vgather_reg(code, hi), dt.uint8))
                reg.vmem_bar(mode="vst_vld")
            vec_pipe_barrier(PIPE.ALL)
            mem_copy(from_tensor(q, dt.float8_e4m3fn, make_layout((1024,)), offset=idx_core * 1024), dest)
            mem_copy(from_tensor(sf, dt.uint8, make_layout((32,)), offset=idx_core * 32), sf_local[:32])
            vec_pipe_barrier(PIPE.MTE3)
            set_ctrl(saved)

    @host
    def invoke(x, res, post, comb, rows, hidden, q, sf):
        _post_mx[60](x, res, post, comb, rows, hidden, q, sf)

    spec = d.TensorSpec
    return d.compile(
        invoke,
        spec((6, 5120), dt.bfloat16),
        spec((6, 4, 5120), dt.bfloat16),
        spec((6, 4), dt.float32),
        spec((6, 4, 4), dt.float32),
        spec((6, 6144), dt.bfloat16),
        spec((6, 4, 5120), dt.bfloat16),
        spec((6, 6144), dt.float8_e4m3fn),
        spec((1152,), dt.uint8),
    )


@device_program
def _compile_engram_wkv():
    # One AIC owns 128 columns and keeps the accumulator for the full K.
    from .._internal import ascendc

    aot = ascendc.program("engram_wkv")
    if aot is not None:
        return aot
    block, size, depth, hint = 128, 512, 5, 4
    import cannbotdsl as d
    from cannbotdsl import Buffer, MemLoc, Tensor, copy_options, get_block_idx, host, kernel, mem_copy
    from cannbotdsl import dtypes as dt
    from cannbotdsl.ops.matmul import matmul
    from cannbotdsl.ring_buffer import RingBuffer
    from cannbotdsl.tensor import from_tensor, make_layout, tile_slice

    count = 6144 // size
    unroll = size // 256
    cores = 3200 // block

    @kernel(schedmode=1)
    def _engram_wkv(x: Tensor, xs: Tensor, w: Tensor, ws: Tensor, out: Tensor):
        core = dt.int64(get_block_idx())
        a = Buffer(MemLoc.L1, dt.float8_e4m3fn, make_layout((16, 6144)))
        b = RingBuffer(MemLoc.L1, dt.float8_e4m3fn, make_layout((block, size)), depth=depth)
        sa = Buffer(MemLoc.L1, dt.float8_e8m0, make_layout((192, 16))).permute(1, 0)
        sb = Buffer(MemLoc.L1, dt.float8_e8m0, make_layout((192, block)))
        left = RingBuffer(MemLoc.L0A, dt.float8_e4m3fn, make_layout((16, 256)), depth=2)
        right = RingBuffer(MemLoc.L0B, dt.float8_e4m3fn, make_layout((block, 256)), depth=2)
        acc = Buffer(MemLoc.L0C, dt.float32, make_layout((16, block)))
        mem_copy(a[:6, None], x)
        mem_copy(sa[:6, None], xs.view(dtype=dt.float8_e8m0))
        mem_copy(
            sb.permute(1, 0),
            tile_slice(ws.view(dtype=dt.float8_e8m0), (block, 192), (core, 0)),
            options=copy_options(l2_cache_ctl=hint),
        )
        y = from_tensor(acc, dt.float32, make_layout((16, block)))
        for tile in d.range(count, unroll=count):
            wb = from_tensor(w, dt.uint8, make_layout((block * size,)), offset=(core * count + tile) * block * size)
            mem_copy(
                from_tensor(b.next_write(), dt.uint8, make_layout((block * size,)), data_format="nd"),
                wb,
                options=copy_options(l2_cache_ctl=hint),
            )
            weight = b.next_read()
            for i in d.range(unroll, unroll=unroll):
                step = tile * unroll + i
                ax, bx = left.next_write(), right.next_write()
                mem_copy(
                    ax,
                    tile_slice(a, (16, 256), (0, step)),
                    options=copy_options(mx_scale=tile_slice(sa, (16, 8), (0, step))),
                )
                mem_copy(
                    bx,
                    tile_slice(weight, (block, 256), (0, i)),
                    options=copy_options(mx_scale=tile_slice(sb, (8, block), (step, 0))),
                )
                y = matmul(y, ax, bx, init=(step == 0), mx_mode=True, unit_flag=dt.int32(3 if step == 23 else 2))
        mem_copy(
            tile_slice(out, (6, block), (0, core)),
            y[:6, None].convert(dt.bfloat16),
            options=copy_options(unit_flag=3),
        )

    @host
    def launch(x, xs, w, ws, out):
        _engram_wkv[cores](x, xs, w, ws, out)

    spec = d.TensorSpec
    return d.compile(
        launch,
        spec((6, 6144), dt.float8_e4m3fn),
        spec((6, 192), dt.uint8),
        spec((3200 * 6144,), dt.uint8),
        spec((3200, 192), dt.uint8),
        spec((6, 3200), dt.bfloat16),
    )


@device_program
def _compile_m10_quant():
    """Quantize all six local Engram rows using the native scale_alg=0 rounding points."""
    from .._internal import ascendc

    aot = ascendc.program("engram_m10_quant")
    if aot is not None:
        return aot
    import cannbotdsl as d
    from cannbotdsl import (
        PIPE,
        Buffer,
        MemLoc,
        Tensor,
        get_block_idx,
        get_ctrl,
        host,
        kernel,
        mem_copy,
        set_ctrl,
    )
    from cannbotdsl import (
        dtypes as dt,
    )
    from cannbotdsl.lang import vf
    from cannbotdsl.ops import reg
    from cannbotdsl.ops.sync import vec_pipe_barrier
    from cannbotdsl.tensor import make_layout

    tile = 1024
    groups = tile // 32
    vf_iters = tile // 64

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

    @kernel
    def _m10_quant(x: Tensor, q: Tensor, sf: Tensor):
        core = dt.int64(get_block_idx())
        quantize(x, q, sf, core)

    @host
    def launch(x, q, sf):
        _m10_quant[36](x, q, sf)

    sp = d.TensorSpec
    return d.compile(
        launch,
        sp((36864,), dt.bfloat16),
        sp((36864,), dt.float8_e4m3fn),
        sp((1152,), dt.uint8),
    )


@device_program
def _compile_m10_wkv_nd():
    # One AIC owns 128 columns and keeps the accumulator for the full K.
    from .._internal import ascendc

    aot = ascendc.program("engram_m10_wkv_nd")
    if aot is not None:
        return aot
    block, size, depth, hint = 128, 768, 4, 4
    import cannbotdsl as d
    from cannbotdsl import Buffer, MemLoc, Tensor, copy_options, get_block_idx, host, kernel, mem_copy
    from cannbotdsl import dtypes as dt
    from cannbotdsl.ops.matmul import matmul
    from cannbotdsl.ring_buffer import RingBuffer
    from cannbotdsl.tensor import from_tensor, make_layout, tile_slice

    count = 6144 // size
    unroll = size // 256
    cores = 3200 // block

    @kernel(schedmode=1)
    def _m10_wkv_nd(x: Tensor, xs: Tensor, w: Tensor, ws: Tensor, out: Tensor):
        core = dt.int64(get_block_idx())
        a = Buffer(MemLoc.L1, dt.float8_e4m3fn, make_layout((16, 6144)))
        b = RingBuffer(MemLoc.L1, dt.float8_e4m3fn, make_layout((block, size)), depth=depth)
        sa = Buffer(MemLoc.L1, dt.float8_e8m0, make_layout((192, 16))).permute(1, 0)
        sb = Buffer(MemLoc.L1, dt.float8_e8m0, make_layout((192, block)))
        left = RingBuffer(MemLoc.L0A, dt.float8_e4m3fn, make_layout((16, 256)), depth=2)
        right = RingBuffer(MemLoc.L0B, dt.float8_e4m3fn, make_layout((block, 256)), depth=2)
        acc = Buffer(MemLoc.L0C, dt.float32, make_layout((16, block)))
        mem_copy(a[:6, None], x)
        mem_copy(sa[:6, None], xs.view(dtype=dt.float8_e8m0))
        mem_copy(
            sb.permute(1, 0),
            tile_slice(ws.view(dtype=dt.float8_e8m0), (block, 192), (core, 0)),
            options=copy_options(l2_cache_ctl=hint),
        )
        y = from_tensor(acc, dt.float32, make_layout((16, block)))
        for tile in d.range(count, unroll=count):
            src = from_tensor(
                w, dt.float8_e4m3fn, make_layout((block, 6144)), offset=core * block * 6144, data_format="nd"
            )
            mem_copy(b.next_write(), tile_slice(src, (block, size), (0, tile)), options=copy_options(l2_cache_ctl=hint))
            weight = b.next_read()
            for i in d.range(unroll, unroll=unroll):
                step = tile * unroll + i
                ax, bx = left.next_write(), right.next_write()
                mem_copy(
                    ax,
                    tile_slice(a, (16, 256), (0, step)),
                    options=copy_options(mx_scale=tile_slice(sa, (16, 8), (0, step))),
                )
                mem_copy(
                    bx,
                    tile_slice(weight, (block, 256), (0, i)),
                    options=copy_options(mx_scale=tile_slice(sb, (8, block), (step, 0))),
                )
                y = matmul(y, ax, bx, init=(step == 0), mx_mode=True, unit_flag=dt.int32(3 if step == 23 else 2))
        mem_copy(
            tile_slice(out, (6, block), (0, core)),
            y[:6, None].convert(dt.bfloat16),
            options=copy_options(unit_flag=3),
        )

    @host
    def launch(x, xs, w, ws, out):
        _m10_wkv_nd[cores](x, xs, w, ws, out)

    spec = d.TensorSpec
    return d.compile(
        launch,
        spec((6, 6144), dt.float8_e4m3fn),
        spec((6, 192), dt.uint8),
        spec((3200 * 6144,), dt.uint8),
        spec((3200, 192), dt.uint8),
        spec((6, 3200), dt.bfloat16),
    )


def pack_wkv(weight: torch.Tensor) -> torch.Tensor:
    """Pack contiguous [3200,6144] E4M3 weights once per load, outside capture."""
    check_tensor(weight, (3200, 6144), torch.float8_e4m3fn)
    if weight.device.type == "npu" and torch.npu.is_current_stream_capturing():
        raise RuntimeError("Pack Engram weights before capture")
    return weight.view(torch.uint8).view(25, 8, 16, 192, 32).permute(0, 3, 1, 2, 4).contiguous().view(-1)


def post_quantize(
    x: torch.Tensor, res: torch.Tensor, post: torch.Tensor, comb: torch.Tensor, rows: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return HC BF16 [6,4,5120], E4M3 [6,6144] and E8M0 bytes [6,96,2]."""
    check_device(x, res, post, comb, rows)
    check_tensor(x, (6, 5120), torch.bfloat16)
    check_tensor(res, (6, 4, 5120), torch.bfloat16)
    check_tensor(post, (6, 4), torch.float32)
    check_tensor(comb, (6, 4, 4), torch.float32)
    check_tensor(rows, (6, 6144), torch.bfloat16)
    q = torch.empty_like(rows, dtype=torch.float8_e4m3fn)
    sf = torch.empty(1152, dtype=torch.uint8, device=rows.device)
    hidden = torch.empty_like(res)
    _compile_engram_post_mx()(x, res, post, comb, rows, hidden, q, sf)
    return hidden, q, sf.view(6, 96, 2)


def quantize_rows(rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize contiguous [6,6144] BF16 table rows with 32-element scale groups."""
    check_device(rows)
    check_tensor(rows, (6, 6144), torch.bfloat16)
    q = torch.empty((6, 6144), device=rows.device, dtype=torch.float8_e4m3fn)
    sf = torch.empty((6, 192), device=rows.device, dtype=torch.uint8)
    _compile_m10_quant()(rows.view(-1), q.view(-1), sf.view(-1))

    return q, sf


def project_wkv(
    q: torch.Tensor, scales: torch.Tensor, weight: torch.Tensor, weight_scales: torch.Tensor, *, packed: bool
) -> torch.Tensor:
    """Project MX activations to BF16 [6,3200] with ND or explicitly packed E4M3 weights."""
    check_device(q, scales, weight, weight_scales)
    check_tensor(q, (6, 6144), torch.float8_e4m3fn)
    check_tensor(scales.view(6, 192), (6, 192), torch.uint8)
    check_tensor(weight_scales, (3200, 192), torch.uint8)
    if packed:
        check_tensor(weight, (3200 * 6144,), torch.uint8)
    else:
        check_tensor(weight, (3200, 6144), torch.float8_e4m3fn)
    program = _compile_engram_wkv() if packed else _compile_m10_wkv_nd()
    out = torch.empty((6, 3200), device=q.device, dtype=torch.bfloat16)
    program(q, scales.view(6, 192), weight.view(torch.uint8).view(-1), weight_scales, out)
    return out


def run_engram_layer_fused(
    rows: torch.Tensor,
    hidden: torch.Tensor,
    weight: torch.Tensor,
    weight_scales: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    mask: torch.Tensor,
    ubmem_ctx: UbMemWindowContext,
    *,
    eps: float,
    packed: bool,
    hc_post: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    writeback: bool = False,
) -> torch.Tensor:
    """Project [6,6144] BF16 rows, gather eight shards and gate [6,4,5120] residuals.

    Supply (x, post, comb) to combine HC post and quantization. That path
    writes its private intermediate, leaving the original residual untouched.
    """
    from .gate_triton import fused_engram_gate

    check_tensor(hidden, (6, 4, 5120), torch.bfloat16, contiguous=False)
    if hc_post is None:
        q, sf = quantize_rows(rows)
    else:
        x, post, comb = hc_post
        hidden, q, sf = post_quantize(x, hidden, post, comb, rows)
        writeback = True
    part = project_wkv(q, sf, weight, weight_scales, packed=packed)
    kv = ubmem_ctx.all_gather_last_dim_2d(part)
    return fused_engram_gate(hidden, kv, q_weight, k_weight, mask, eps, writeback=writeback)
