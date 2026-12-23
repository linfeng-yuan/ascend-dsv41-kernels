# SPDX-License-Identifier: Apache-2.0
"""Single-request C2 compression and the six-token projection fallback."""

from functools import cache

import torch

from .._internal.core_grid import TRACK_F_GRID, stream_grid
from .._internal.sync_contract import STANDALONE_COMPRESS_PROJECTION_READY


@cache
def _compile():
    import cannbotdsl as d
    from cannbotdsl import Buffer, MemLoc, Tensor, copy_options, get_block_idx, host, kernel, mem_copy
    from cannbotdsl import dtypes as dt
    from cannbotdsl.ops.matmul import matmul
    from cannbotdsl.ring_buffer import RingBuffer
    from cannbotdsl.tensor import make_layout, tile_slice

    step = 512

    @kernel
    def _c2_t6(x: Tensor, weight: Tensor, out: Tensor):
        col = dt.int64(get_block_idx()) * 32
        a = Buffer(MemLoc.L1, dt.bfloat16, make_layout((16, 5120)))
        w = RingBuffer(MemLoc.L1, dt.bfloat16, make_layout((32, step)), depth=3)
        ax = RingBuffer(MemLoc.L0A, dt.bfloat16, make_layout((16, step)), depth=2)
        bx = RingBuffer(MemLoc.L0B, dt.bfloat16, make_layout((32, step)), depth=2)
        acc = Buffer(MemLoc.L0C, dt.float32, make_layout((16, 32)))
        mem_copy(a[:6, None], x)
        for i in d.range(5120 // step, unroll=5):
            mem_copy(
                w.next_write(),
                weight[col : col + 32, i * step : (i + 1) * step],
                options=copy_options(l2_cache_ctl=4),
            )
            mem_copy(ax.next_write(), tile_slice(a, (16, step), (0, i)))
            mem_copy(bx.next_write(), w.next_read())
            matmul(acc, ax.next_read(), bx.next_read(), init=i == 0, unit_flag=3 if i == 5120 // step - 1 else 2)
        mem_copy(out[None, col : col + 32], acc[:6, None], options=copy_options(unit_flag=3))

    @host
    def launch(x, weight, out):
        _c2_t6[32](x, weight, out)

    return d.compile(
        launch,
        d.TensorSpec((6, 5120), dt.bfloat16),
        d.TensorSpec((1024, 5120), dt.bfloat16),
        d.TensorSpec((6, 1024), dt.float32),
    )


def project_t6(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Project BF16 [6, 5120] hidden rows with BF16 [1024, 5120] C2 weights to FP32."""
    out = x.new_empty((6, 1024), dtype=torch.float32)
    _compile()(x.detach(), weight.detach(), out)
    return out


@cache
def compile_c2_compress(rows, pages, prefix_stride=None, *, body_only=False):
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
        kernel,
        mem_copy,
        scalar,
    )
    from cannbotdsl import dtypes as dt
    from cannbotdsl.lang import vf
    from cannbotdsl.ops import reg
    from cannbotdsl.ops.cube import set_mmad_direction
    from cannbotdsl.ops.matmul import matmul
    from cannbotdsl.ops.reg.cast import RoundingMode
    from cannbotdsl.ops.sync import vec_pipe_barrier
    from cannbotdsl.ring_buffer import RingBuffer
    from cannbotdsl.tensor import from_tensor, make_layout, tile_slice

    step = 512

    decorate = d.jit if prefix_stride is not None or body_only else kernel

    @decorate
    def _c2(
        x: Tensor,
        weight: Tensor,
        scratch: Tensor,
        gamma: Tensor,
        meta: Tensor,
        ring: Tensor,
        out: Tensor,
        eps: dt.float32,
    ):
        core = dt.int64(get_block_idx())
        set_mmad_direction("n")
        fence = d.BlockSync("all_cube_to_vec", flag_id=STANDALONE_COMPRESS_PROJECTION_READY)
        if is_aic():
            # Change only the storage order of the results to match the FP32 history.
            col = (core + 16) % 32 * 32
            a = Buffer(MemLoc.L1, dt.bfloat16, make_layout((16, 5120)))
            w = RingBuffer(MemLoc.L1, dt.bfloat16, make_layout((32, 1024)), depth=3)
            ax = RingBuffer(MemLoc.L0A, dt.bfloat16, make_layout((16, step)), depth=2)
            bx = RingBuffer(MemLoc.L0B, dt.bfloat16, make_layout((32, step)), depth=2)
            acc = Buffer(MemLoc.L0C, dt.float32, make_layout((16, 32)))
            mem_copy(a[:rows, None], x)
            for tile in d.range(5, unroll=5):
                mem_copy(
                    w.next_write(), tile_slice(weight, (32, 1024), (core, tile)), options=copy_options(l2_cache_ctl=4)
                )
                wt = w.next_read()
                for half in d.range(2, unroll=2):
                    i = tile * 2 + half
                    mem_copy(ax.next_write(), tile_slice(a, (16, step), (0, i)))
                    mem_copy(bx.next_write(), tile_slice(wt, (32, step), (0, half)))
                    matmul(
                        acc, ax.next_read(), bx.next_read(), init=i == 0, unit_flag=3 if i == 5120 // step - 1 else 2
                    )
            mem_copy(scratch[None, col : col + 32], acc[:rows, None], options=copy_options(unit_flag=3))
        fence.arrive(PIPE.FIXPIPE)
        if is_aiv():
            lane = core * 2 + get_subblock_id()
            row = lane % 8
            start = dt.int64(scalar.load_bypass(meta.ptr(0)))
            used = dt.int64(scalar.load_bypass(meta.ptr(1)))
            base = dt.int64(scalar.load_bypass(meta.ptr(3)))
            page = dt.int64(scalar.load_bypass(meta.ptr(4)))
            pos = start + row - base
            live = (page > 0) and (page < (ring.shape[0] // 32)) and (row >= base) and (row < base + used)
            now = Buffer(MemLoc.UB, dt.float32, make_layout((1024,)))
            previous = Buffer(MemLoc.UB, dt.float32, make_layout((1024,)))
            g = Buffer(MemLoc.UB, dt.bfloat16, make_layout((512,)))
            pooled = Buffer(MemLoc.UB, dt.float32, make_layout((512,)))
            result = Buffer(MemLoc.UB, dt.bfloat16, make_layout((512,)))
            if lane < rows:
                mem_copy(g, gamma)
                # This request writes at most seven consecutive slots. Its
                # only historical read (start - 1) cannot alias those writes.
                if live and pos % 2 == 1 and row == base:
                    hist = page * 32 + (pos - 1) % 32
                    mem_copy(previous, ring[hist : hist + 1, None].reshape(1024))
            fence.wait(PIPE.S)
            # Disjoint vector lanes publish the same FP32 history while the
            # completed pairs are pooled.  Only start-1 can read the old ring.
            if lane >= 8 and lane < 8 + rows and live:
                mem_copy(now, scratch[row : row + 1, None].reshape(1024))
                vec_pipe_barrier(PIPE.ALL)
                dst = page * 32 + pos % 32
                mem_copy(ring[dst : dst + 1, None].reshape(1024), now)
            if lane < rows:
                if live and pos % 2 == 1:
                    mem_copy(now, scratch[row : row + 1, None].reshape(1024))
                    if row > base:
                        mem_copy(
                            previous,
                            from_tensor(
                                scratch, dt.float32, make_layout((1024,)), offset=(row - 1) * 4096, data_format="nd"
                            ),
                        )
                    vec_pipe_barrier(PIPE.ALL)
                    with vf(mode="simd"):
                        m = reg.full_mask()
                        for c in d.range(0, 512, 64, unroll=8):
                            x0 = reg.vload(previous, c)
                            x1 = reg.vload(now, c)
                            s0 = reg.vload(previous, c + 512)
                            s1 = reg.vload(now, c + 512)
                            mx = reg.vmax(s0, s1, mask=m)
                            a0 = reg.vexp(reg.vsub(s0, mx, mask=m), mask=m)
                            a1 = reg.vexp(reg.vsub(s1, mx, mask=m), mask=m)
                            denom = reg.vadd(a0, a1, mask=m)
                            left = reg.vmul(reg.vdiv(a0, denom, mask=m), x0, mask=m)
                            right = reg.vmul(reg.vdiv(a1, denom, mask=m), x1, mask=m)
                            y = reg.vcast(reg.vadd(left, right, mask=m), dt.bfloat16, mask=m, rounding=RoundingMode.RN)
                            fp = reg.vcast(y, dt.float32, mask=m)
                            reg.vstore(pooled, c, fp, m)
                        # Match the reference 512-wide RMSNorm reduction order:
                        # add squares 256 apart then fold adjacent pairs.
                        reg.vmem_bar(mode="vst_vld")
                        lo0 = reg.vload(pooled, 0)
                        hi0 = reg.vload(pooled, 256)
                        z0 = reg.vadd(reg.vmul(lo0, lo0, mask=m), reg.vmul(hi0, hi0, mask=m), mask=m)
                        s0 = reg.vreduce_sum(z0, mask=m)
                        lo1 = reg.vload(pooled, 64)
                        hi1 = reg.vload(pooled, 320)
                        z1 = reg.vadd(reg.vmul(lo1, lo1, mask=m), reg.vmul(hi1, hi1, mask=m), mask=m)
                        s1 = reg.vreduce_sum(z1, mask=m)
                        lo2 = reg.vload(pooled, 128)
                        hi2 = reg.vload(pooled, 384)
                        z2 = reg.vadd(reg.vmul(lo2, lo2, mask=m), reg.vmul(hi2, hi2, mask=m), mask=m)
                        s2 = reg.vreduce_sum(z2, mask=m)
                        lo3 = reg.vload(pooled, 192)
                        hi3 = reg.vload(pooled, 448)
                        z3 = reg.vadd(reg.vmul(lo3, lo3, mask=m), reg.vmul(hi3, hi3, mask=m), mask=m)
                        s3 = reg.vreduce_sum(z3, mask=m)
                        ss = reg.vadd(reg.vadd(s0, s1, mask=m), reg.vadd(s2, s3, mask=m), mask=m)
                        var = reg.vadds(reg.vmuls(ss, dt.float32(1.0 / 512), mask=m), eps, mask=m)
                        one = reg.vdups(dt.float32(1.0), dtype=dt.float32)
                        rs = reg.vdiv(one, reg.vsqrt(var, mask=m), mask=m)
                        sq = reg.vmul(rs, rs, mask=m)
                        err = reg.vmula(reg.vmuls(sq, dt.float32(-1.0), mask=m), rs, rs, mask=m)
                        neg = reg.vmuls(var, dt.float32(-1.0), mask=m)
                        residual = reg.vmula(one, neg, sq, mask=m)
                        residual = reg.vmula(residual, neg, err, mask=m)
                        rs = reg.vmula(rs, reg.vmuls(rs, dt.float32(0.5), mask=m), residual, mask=m)
                        rms = reg.vdup(rs, mask=m)
                        reg.vmem_bar(mode="vst_vld")
                        for c in d.range(0, 512, 64, unroll=8):
                            gf = reg.vcast(
                                reg.vload_unpack(g, c, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=m
                            )
                            val = reg.vmul(reg.vmul(reg.vload(pooled, c), rms, mask=m), gf, mask=m)
                            y = reg.vcast(val, dt.bfloat16, mask=m, rounding=RoundingMode.RN)
                            reg.vstore_pack(result, c, y, m, pack_mode=reg.PackMode.B32_TO_B16)
                else:
                    vec_pipe_barrier(PIPE.ALL)
                    with vf(mode="simd"):
                        m = reg.full_mask()
                        zero = reg.vdups(dt.float32(0.0), dtype=dt.float32)
                        for c in d.range(0, 512, 64, unroll=8):
                            # RMSNorm of a zero row retains the sign of gamma.
                            gf = reg.vcast(
                                reg.vload_unpack(g, c, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=m
                            )
                            val = reg.vmul(zero, gf, mask=m)
                            reg.vstore_pack(
                                result, c, reg.vcast(val, dt.bfloat16, mask=m), m, pack_mode=reg.PackMode.B32_TO_B16
                            )
                vec_pipe_barrier(PIPE.ALL)
                mem_copy(out[row : row + 1, None].reshape(512), result)

    if body_only:
        return _c2

    @host
    def launch(x, weight, scratch, gamma, meta, ring, out, eps: dt.float32):
        _c2[32](x, weight, scratch, gamma, meta, ring, out, eps)

    specs = (
        d.TensorSpec((rows, 5120), dt.bfloat16),
        d.TensorSpec((1024, 5120), dt.bfloat16),
        d.TensorSpec((rows, 1024), dt.float32),
        d.TensorSpec((512,), dt.bfloat16),
        d.TensorSpec((5,), dt.int32),
        d.TensorSpec((d.Dim("RING_ROWS", min=32), 1024), dt.float32),
        d.TensorSpec((rows, 512), dt.bfloat16),
        dt.float32,
    )

    if prefix_stride is None:
        return d.compile(launch, *specs)
    from cannbotdsl.ops.sync import cube_pipe_barrier

    from .qkv_prelude import compile_qkv_prelude

    project, prefix = compile_qkv_prelude(rows, prefix_stride, False, indexed=True, body_only=True)

    @kernel(schedmode=1)
    def _qkv_index_c2(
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
        cw: Tensor,
        tmp: Tensor,
        gain: Tensor,
        meta: Tensor,
        ring: Tensor,
        latent: Tensor,
        eps: dt.float32,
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
            h_bf16,
            iq_nz,
            iq_sf,
            iw_nz,
            w_part,
            iq_out,
            is_out,
            iw_out,
        )
        # Recycle on-chip allocations per local pipeline. No C2 operand
        # depends on a different core's QKV output or on QKV scratch.
        cube_pipe_barrier(PIPE.ALL)
        vec_pipe_barrier(PIPE.ALL)
        d.onchip_rewind(reset_sync_id=False)
        _c2(h_bf16, cw, tmp, gain, meta, ring, latent, eps)

    @host
    def launch_joint(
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
        cw: Tensor,
        tmp: Tensor,
        gain: Tensor,
        meta: Tensor,
        ring: Tensor,
        latent: Tensor,
        eps: dt.float32,
    ):
        _qkv_index_c2[32](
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
            cw,
            tmp,
            gain,
            meta,
            ring,
            latent,
            eps,
        )

    return d.compile(launch_joint, *prefix, *specs[1:])


@cache
def compile_c1_compress(rows, prefix_stride=None, *, body_only=False):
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
        kernel,
        mem_copy,
    )
    from cannbotdsl import dtypes as dt
    from cannbotdsl.lang import vf
    from cannbotdsl.ops import reg
    from cannbotdsl.ops.cube import set_mmad_direction
    from cannbotdsl.ops.matmul import matmul
    from cannbotdsl.ops.reg.cast import RoundingMode
    from cannbotdsl.ops.sync import vec_pipe_barrier
    from cannbotdsl.ring_buffer import RingBuffer
    from cannbotdsl.tensor import make_layout, tile_slice

    # One 16-channel output tile per Cube. FIXPIPE rounds the 5120-wide
    # FP32 contraction to BF16 once, at the same boundary as wkv.forward.
    step = 1024

    decorate = d.jit if prefix_stride is not None or body_only else kernel

    @decorate
    def _c1(
        x: Tensor,
        weight: Tensor,
        scratch: Tensor,
        gamma: Tensor,
        out: Tensor,
        eps: dt.float32,
    ):
        core = dt.int64(get_block_idx())
        set_mmad_direction("n")
        fence = d.BlockSync("all_cube_to_vec", flag_id=STANDALONE_COMPRESS_PROJECTION_READY)
        if is_aic():
            col = core * 16
            a = Buffer(MemLoc.L1, dt.bfloat16, make_layout((16, 5120)))
            w = RingBuffer(MemLoc.L1, dt.bfloat16, make_layout((16, step)), depth=3)
            ax = RingBuffer(MemLoc.L0A, dt.bfloat16, make_layout((16, step)), depth=2)
            bx = RingBuffer(MemLoc.L0B, dt.bfloat16, make_layout((16, step)), depth=2)
            acc = Buffer(MemLoc.L0C, dt.float32, make_layout((16, 16)))
            mem_copy(a[:rows, None], x)
            for i in d.range(5120 // step, unroll=5120 // step):
                mem_copy(
                    w.next_write(), tile_slice(weight, (16, step), (core, i)), options=copy_options(l2_cache_ctl=4)
                )
                mem_copy(ax.next_write(), tile_slice(a, (16, step), (0, i)))
                mem_copy(bx.next_write(), w.next_read())
                matmul(acc, ax.next_read(), bx.next_read(), init=i == 0, unit_flag=3 if i == 5120 // step - 1 else 2)
            mem_copy(scratch[None, col : col + 16], acc[:rows, None], options=copy_options(unit_flag=3))
        fence.arrive(PIPE.FIXPIPE)
        if is_aiv():
            row = core * 2 + get_subblock_id()
            g = Buffer(MemLoc.UB, dt.bfloat16, make_layout((512,)))
            rounded = Buffer(MemLoc.UB, dt.bfloat16, make_layout((512,)))
            pooled = Buffer(MemLoc.UB, dt.float32, make_layout((512,)))
            result = Buffer(MemLoc.UB, dt.bfloat16, make_layout((512,)))
            if row < rows:
                mem_copy(g, gamma)
            fence.wait(PIPE.S)
            if row < rows:
                mem_copy(rounded, scratch[row : row + 1, None].reshape(512))
                vec_pipe_barrier(PIPE.ALL)
                with vf(mode="simd"):
                    m = reg.full_mask()
                    for c in d.range(0, 512, 64, unroll=8):
                        y = reg.vload_unpack(rounded, c, unpack_mode=reg.UnpackMode.B16_TO_B32)
                        reg.vstore(pooled, c, reg.vcast(y, dt.float32, mask=m), m)
                    # Match the reference 512-wide RMSNorm reduction order:
                    # add squares 256 apart then fold adjacent pairs.
                    reg.vmem_bar(mode="vst_vld")
                    lo0 = reg.vload(pooled, 0)
                    hi0 = reg.vload(pooled, 256)
                    z0 = reg.vadd(reg.vmul(lo0, lo0, mask=m), reg.vmul(hi0, hi0, mask=m), mask=m)
                    s0 = reg.vreduce_sum(z0, mask=m)
                    lo1 = reg.vload(pooled, 64)
                    hi1 = reg.vload(pooled, 320)
                    z1 = reg.vadd(reg.vmul(lo1, lo1, mask=m), reg.vmul(hi1, hi1, mask=m), mask=m)
                    s1 = reg.vreduce_sum(z1, mask=m)
                    lo2 = reg.vload(pooled, 128)
                    hi2 = reg.vload(pooled, 384)
                    z2 = reg.vadd(reg.vmul(lo2, lo2, mask=m), reg.vmul(hi2, hi2, mask=m), mask=m)
                    s2 = reg.vreduce_sum(z2, mask=m)
                    lo3 = reg.vload(pooled, 192)
                    hi3 = reg.vload(pooled, 448)
                    z3 = reg.vadd(reg.vmul(lo3, lo3, mask=m), reg.vmul(hi3, hi3, mask=m), mask=m)
                    s3 = reg.vreduce_sum(z3, mask=m)
                    ss = reg.vadd(reg.vadd(s0, s1, mask=m), reg.vadd(s2, s3, mask=m), mask=m)
                    var = reg.vadds(reg.vmuls(ss, dt.float32(1.0 / 512), mask=m), eps, mask=m)
                    one = reg.vdups(dt.float32(1.0), dtype=dt.float32)
                    rs = reg.vdiv(one, reg.vsqrt(var, mask=m), mask=m)
                    sq = reg.vmul(rs, rs, mask=m)
                    err = reg.vmula(reg.vmuls(sq, dt.float32(-1.0), mask=m), rs, rs, mask=m)
                    neg = reg.vmuls(var, dt.float32(-1.0), mask=m)
                    residual = reg.vmula(one, neg, sq, mask=m)
                    residual = reg.vmula(residual, neg, err, mask=m)
                    rs = reg.vmula(rs, reg.vmuls(rs, dt.float32(0.5), mask=m), residual, mask=m)
                    rms = reg.vdup(rs, mask=m)
                    reg.vmem_bar(mode="vst_vld")
                    for c in d.range(0, 512, 64, unroll=8):
                        gf = reg.vcast(
                            reg.vload_unpack(g, c, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=m
                        )
                        val = reg.vmul(reg.vmul(reg.vload(pooled, c), rms, mask=m), gf, mask=m)
                        y = reg.vcast(val, dt.bfloat16, mask=m, rounding=RoundingMode.RN)
                        reg.vstore_pack(result, c, y, m, pack_mode=reg.PackMode.B32_TO_B16)
                vec_pipe_barrier(PIPE.ALL)
                mem_copy(out[row : row + 1, None].reshape(512), result)

    if body_only:
        return _c1

    @host
    def launch(x, weight, scratch, gamma, out, eps: dt.float32):
        _c1[32](x, weight, scratch, gamma, out, eps)

    specs = (
        d.TensorSpec((rows, 5120), dt.bfloat16),
        d.TensorSpec((512, 5120), dt.bfloat16),
        d.TensorSpec((rows, 512), dt.bfloat16),
        d.TensorSpec((512,), dt.bfloat16),
        d.TensorSpec((rows, 512), dt.bfloat16),
        dt.float32,
    )

    if prefix_stride is None:
        return d.compile(launch, *specs)
    from cannbotdsl.ops.sync import cube_pipe_barrier

    from .qkv_prelude import compile_qkv_prelude

    project, prefix = compile_qkv_prelude(rows, prefix_stride, False, indexed=True, body_only=True)

    @kernel(schedmode=1)
    def _qkv_index_c1(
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
        cw: Tensor,
        tmp: Tensor,
        gain: Tensor,
        latent: Tensor,
        eps: dt.float32,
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
            h_bf16,
            iq_nz,
            iq_sf,
            iw_nz,
            w_part,
            iq_out,
            is_out,
            iw_out,
        )
        # Recycle on-chip allocations per local pipeline. No C1 operand
        # depends on a different core's QKV output or on QKV scratch.
        cube_pipe_barrier(PIPE.ALL)
        vec_pipe_barrier(PIPE.ALL)
        d.onchip_rewind(reset_sync_id=False)
        _c1(h_bf16, cw, tmp, gain, latent, eps)

    @host
    def launch_joint(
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
        cw: Tensor,
        tmp: Tensor,
        gain: Tensor,
        latent: Tensor,
        eps: dt.float32,
    ):
        _qkv_index_c1[32](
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
            cw,
            tmp,
            gain,
            latent,
            eps,
        )

    return d.compile(launch_joint, *prefix, *specs[1:])


def run_c2_compress(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    projected: torch.Tensor,
    gamma: torch.Tensor,
    metadata: torch.Tensor,
    ring: torch.Tensor,
    out: torch.Tensor,
    eps: float,
) -> None:
    """Compress six rows of one request into the caller's C2 latent and ring state."""
    if hidden.shape != (6, 5120) or ring.ndim != 2 or ring.shape[0] % 32:
        raise ValueError("Expected six hidden rows and a 32-row-aligned C2 state ring")
    stream_grid(torch.npu.current_stream(), TRACK_F_GRID)
    compile_c2_compress(6, ring.shape[0] // 32)(hidden, weight, projected, gamma, metadata, ring, out, eps)
