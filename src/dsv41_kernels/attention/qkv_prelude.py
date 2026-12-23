# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Fused 4-in-1 Decode Attention Prelude (Weapon 6A):
QKV_A (32-AIC Split-K=2 1D NZ) + QNorm+MXFP8 + SWA_KV_Write + Q-B+RoPE.

"""

from __future__ import annotations

import threading
from functools import cache

import cannbotdsl as d
import torch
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
    scalar,
    set_ctrl,
)
from cannbotdsl import (
    dtypes as dt,
)
from cannbotdsl.lang import vf
from cannbotdsl.ops import reg
from cannbotdsl.ops.matmul import matmul
from cannbotdsl.ops.reg.cast import RoundingMode
from cannbotdsl.ops.sync import cube_pipe_barrier, onchip_rewind, vec_pipe_barrier
from cannbotdsl.ring_buffer import RingBuffer
from cannbotdsl.tensor import from_tensor, make_layout, tile_slice

from .._internal.core_grid import TRACK_F_GRID, stream_grid
from .._internal.sync_contract import FRONT_Q_NORM, FRONT_QKV

H_DIM = 5120
Q_A_WIDTH = 1280
SWA_KV_WIDTH = 512
QKV_WIDTH = Q_A_WIDTH + SWA_KV_WIDTH  # 1792
Q_OUT_WIDTH = 4096
NUM_HEADS = 8
HEAD_DIM = 512
SWA_BLOCK_TOKENS = 128
SWA_ROW_BYTES = 544
SWA_ROW_UNITS = SWA_ROW_BYTES // 32  # 17

SUPPORTED_ROWS = (5, 6)
SUPPORTED_SF_STRIDES = (5, 6, 32)

_KERNEL_CACHE: dict[tuple[int, int, bool, int], object] = {}
_KERNEL_LOCK = threading.RLock()


def pack_qkv_32aic_5chunk(
    w_qkv: torch.Tensor,
    ws_qkv: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack (1792, 5120) FP8 weight & scale into 32-AIC Split-K=2 5-chunk 1D NZ layout."""
    if w_qkv.shape != (QKV_WIDTH, H_DIM):
        raise ValueError(f"Expected w_qkv shape {(QKV_WIDTH, H_DIM)}, got {tuple(w_qkv.shape)}")
    w_u8 = w_qkv.contiguous().view(torch.uint8)
    u = w_u8.reshape(16, 112 // 16, 16, 2, 5, 512 // 32, 32)
    w_nz = u.permute(0, 3, 4, 5, 1, 2, 6).contiguous().reshape(-1)

    if ws_qkv.dtype == torch.int16 and ws_qkv.shape == (QKV_WIDTH, H_DIM // 64):
        s_u8 = ws_qkv.contiguous().view(torch.uint8).reshape(QKV_WIDTH, H_DIM // 32)
    elif ws_qkv.dtype == torch.uint8 and ws_qkv.shape == (QKV_WIDTH, H_DIM // 32):
        s_u8 = ws_qkv.contiguous()
    else:
        raise ValueError(f"Unsupported ws_qkv dtype/shape: {ws_qkv.dtype} {tuple(ws_qkv.shape)}")
    s_32 = s_u8.reshape(16, 112, 2, 80).permute(0, 2, 1, 3).contiguous().reshape(32, 112, 80)
    return w_nz, s_32


def pack_qb_32aic_1d_nz(
    w_qb: torch.Tensor,
    ws_qb: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack Q-B weight and scale into 32-AIC 1D NZ (128x1280/core)."""
    if w_qb.shape == (Q_A_WIDTH, Q_OUT_WIDTH):
        w_row = w_qb.T.contiguous()
    elif w_qb.shape == (Q_OUT_WIDTH, Q_A_WIDTH):
        w_row = w_qb.contiguous()
    else:
        raise ValueError(f"Unsupported w_qb shape: {tuple(w_qb.shape)}")
    u = w_row.view(torch.uint8).reshape(32, 128 // 16, 16, Q_A_WIDTH // 32, 32)
    w_nz = u.permute(0, 3, 1, 2, 4).contiguous().reshape(-1)

    if ws_qb.shape == (Q_A_WIDTH // 64, Q_OUT_WIDTH, 2) and ws_qb.dtype == torch.uint8:
        s_u8 = ws_qb.transpose(0, 1).contiguous().reshape(Q_OUT_WIDTH, Q_A_WIDTH // 32)
    elif ws_qb.shape == (Q_OUT_WIDTH, Q_A_WIDTH // 32) and ws_qb.dtype == torch.uint8:
        s_u8 = ws_qb.contiguous()
    else:
        raise ValueError(f"Unsupported ws_qb dtype/shape: {ws_qb.dtype} {tuple(ws_qb.shape)}")
    return w_nz, s_u8


def compile_qkv_prelude(
    rows: int,
    x_sf_stride: int,
    emit_bf16: bool,
    scale_alg: int = 1,
    *,
    indexed=False,
    body_only=False,
    preloaded_qkv_chunks: int = 0,
    dynamic_index: bool = False,
):
    if rows not in SUPPORTED_ROWS:
        raise ValueError(f"Unsupported rows={rows}")
    if x_sf_stride not in SUPPORTED_SF_STRIDES:
        raise ValueError(f"Unsupported x_sf_stride={x_sf_stride}")
    if preloaded_qkv_chunks not in (0, 4, 5):
        raise ValueError(f"Unsupported preloaded_qkv_chunks={preloaded_qkv_chunks}")

    @d.jit
    def _e2m1(value, inv, m):
        # Strict inequality at all seven midpoints, including 0.75, 1.75, 3.5.
        # Keep the original sign even when a nonzero element scales to zero.
        raw = reg.vreinterpret(value, dt.uint16)
        scaled = reg.vreinterpret(reg.vmul(value, inv, mask=m), dt.uint16)
        a = reg.vbitwise_and(scaled, reg.vdups(0x7FFF, dt.uint16, mask=m), mask=m)
        lo = reg.vselect(
            reg.vdups(1, dt.uint16, mask=m),
            reg.vdups(0, dt.uint16, mask=m),
            cond_mask=reg.vgts(a, dt.uint16(0x3E80), mask=m),
        )
        lo = reg.vselect(reg.vdups(2, dt.uint16, mask=m), lo, cond_mask=reg.vgts(a, dt.uint16(0x3F40), mask=m))
        high = reg.vshr(reg.vadd(a, reg.vdups(31, dt.uint16, mask=m), mask=m), 6, mask=m)
        high = reg.vsub(high, reg.vdups(252, dt.uint16, mask=m), mask=m)
        nib = reg.vselect(lo, high, cond_mask=reg.vlts(a, dt.uint16(0x3F80), mask=m))
        negative = reg.vgts(raw, dt.uint16(0x8000), mask=m)
        return reg.vselect(reg.vbitwise_or(nib, reg.vdups(8, dt.uint16, mask=m), mask=m), nib, cond_mask=negative)

    @d.jit
    def _qkv_body(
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
        h_bf16=None,
        iq_nz=None,
        iq_sf=None,
        iw_nz=None,
        w_part=None,
        iq_out=None,
        is_out=None,
        iw_out=None,
        do_index=None,
    ):
        core = dt.int64(get_block_idx())
        sub = get_subblock_id()
        sync_s1 = d.BlockSync("all_cube_to_vec", flag_id=FRONT_QKV)
        sync_qnorm = d.BlockSync("all_vec_to_cube", flag_id=FRONT_Q_NORM)

        if is_aic():
            nt = core // 2
            sp = core % 2
            if d.const_expr(preloaded_qkv_chunks > 0):
                b1_pre = Buffer(MemLoc.L1, dt.float8_e4m3fn, make_layout((preloaded_qkv_chunks, 112, 512)))
                sb1 = Buffer(MemLoc.L1, dt.float8_e8m0, make_layout((80, 112)))
                a1 = Buffer(MemLoc.L1, dt.float8_e4m3fn, make_layout((16, 2560)))
                sa1 = Buffer(MemLoc.L1, dt.float8_e8m0, make_layout((80, 16))).permute(1, 0)
                aa1 = RingBuffer(MemLoc.L0A, dt.float8_e4m3fn, make_layout((16, 256)), depth=2)
                bb1 = RingBuffer(MemLoc.L0B, dt.float8_e4m3fn, make_layout((112, 256)), depth=2)
                acc1 = Buffer(MemLoc.L0C, dt.float32, make_layout((16, 112)))
                if d.const_expr(preloaded_qkv_chunks < 5):
                    b1_tail = RingBuffer(
                        MemLoc.L1, dt.float8_e4m3fn, make_layout((112, 512)), depth=5 - preloaded_qkv_chunks
                    )
                    for kc_t in d.range(preloaded_qkv_chunks, 5, unroll=5 - preloaded_qkv_chunks):
                        src_t = from_tensor(
                            w_qkv_nz, dt.uint8, make_layout((112 * 512,)), offset=(core * 5 + kc_t) * 112 * 512
                        )
                        mem_copy(
                            from_tensor(b1_tail.next_write(), dt.uint8, make_layout((112 * 512,)), data_format="nd"),
                            src_t,
                            options=copy_options(l2_cache_ctl=4),
                        )
                mem_copy(a1[:rows, None], tile_slice(x_fp8, (rows, 2560), (0, sp)))
                x_sf_view = (
                    from_tensor(
                        x_sf,
                        dt.float8_e8m0,
                        make_layout((40, x_sf_stride, 2)),
                        offset=sp * 40 * x_sf_stride * 2,
                        data_format="nd",
                    )
                    .permute(0, 2, 1)
                    .flatten(0, 1)
                )
                mem_copy(sa1.permute(1, 0)[None, :rows], x_sf_view[None, :rows])
                y1 = from_tensor(acc1, dt.float32, make_layout((16, 112)))
                for kc in d.range(preloaded_qkv_chunks, unroll=preloaded_qkv_chunks):
                    w_rd = from_tensor(b1_pre, dt.float8_e4m3fn, make_layout((112, 512)), offset=kc * 112 * 512)
                    for s in d.range(2, unroll=2):
                        step = kc * 2 + s
                        left, right = aa1.next_write(), bb1.next_write()
                        mem_copy(
                            left,
                            tile_slice(a1, (16, 256), (0, step)),
                            options=copy_options(mx_scale=tile_slice(sa1, (16, 8), (0, step))),
                        )
                        mem_copy(
                            right,
                            tile_slice(w_rd, (112, 256), (0, s)),
                            options=copy_options(mx_scale=tile_slice(sb1, (8, 112), (step, 0))),
                        )
                        y1 = matmul(
                            y1, left, right, init=(step == 0), mx_mode=True, unit_flag=dt.int32(3 if step == 9 else 2)
                        )
                if d.const_expr(preloaded_qkv_chunks < 5):
                    for kc in d.range(preloaded_qkv_chunks, 5, unroll=5 - preloaded_qkv_chunks):
                        w_rd = b1_tail.next_read()
                        for s in d.range(2, unroll=2):
                            step = kc * 2 + s
                            left, right = aa1.next_write(), bb1.next_write()
                            mem_copy(
                                left,
                                tile_slice(a1, (16, 256), (0, step)),
                                options=copy_options(mx_scale=tile_slice(sa1, (16, 8), (0, step))),
                            )
                            mem_copy(
                                right,
                                tile_slice(w_rd, (112, 256), (0, s)),
                                options=copy_options(mx_scale=tile_slice(sb1, (8, 112), (step, 0))),
                            )
                            y1 = matmul(
                                y1, left, right, init=(step == 0), mx_mode=True, unit_flag=dt.int32(3 if step == 9 else 2)
                            )
            else:
                a1 = Buffer(MemLoc.L1, dt.float8_e4m3fn, make_layout((16, 2560)))
                sa1 = Buffer(MemLoc.L1, dt.float8_e8m0, make_layout((80, 16))).permute(1, 0)
                b1 = RingBuffer(MemLoc.L1, dt.float8_e4m3fn, make_layout((112, 512)), depth=5)
                sb1 = Buffer(MemLoc.L1, dt.float8_e8m0, make_layout((80, 112)))
                aa1 = RingBuffer(MemLoc.L0A, dt.float8_e4m3fn, make_layout((16, 256)), depth=2)
                bb1 = RingBuffer(MemLoc.L0B, dt.float8_e4m3fn, make_layout((112, 256)), depth=2)
                acc1 = Buffer(MemLoc.L0C, dt.float32, make_layout((16, 112)))
                mem_copy(a1[:rows, None], tile_slice(x_fp8, (rows, 2560), (0, sp)))
                x_sf_view = (
                    from_tensor(
                        x_sf,
                        dt.float8_e8m0,
                        make_layout((40, x_sf_stride, 2)),
                        offset=sp * 40 * x_sf_stride * 2,
                        data_format="nd",
                    )
                    .permute(0, 2, 1)
                    .flatten(0, 1)
                )
                mem_copy(sa1.permute(1, 0)[None, :rows], x_sf_view[None, :rows])
                mem_copy(
                    sb1.permute(1, 0),
                    from_tensor(
                        ws_qkv_32.view(dtype=dt.float8_e8m0),
                        dt.float8_e8m0,
                        make_layout((112, 80)),
                        offset=core * 112 * 80,
                        data_format="nd",
                    ),
                    options=copy_options(l2_cache_ctl=4),
                )
                y1 = from_tensor(acc1, dt.float32, make_layout((16, 112)))
                for kc in d.range(5, unroll=5):
                    src_1d = from_tensor(w_qkv_nz, dt.uint8, make_layout((112 * 512,)), offset=(core * 5 + kc) * 112 * 512)
                    mem_copy(
                        from_tensor(b1.next_write(), dt.uint8, make_layout((112 * 512,)), data_format="nd"),
                        src_1d,
                        options=copy_options(l2_cache_ctl=4),
                    )
                    w_rd = b1.next_read()
                    for s in d.range(2, unroll=2):
                        step = kc * 2 + s
                        left, right = aa1.next_write(), bb1.next_write()
                        mem_copy(
                            left,
                            tile_slice(a1, (16, 256), (0, step)),
                            options=copy_options(mx_scale=tile_slice(sa1, (16, 8), (0, step))),
                        )
                        mem_copy(
                            right,
                            tile_slice(w_rd, (112, 256), (0, s)),
                            options=copy_options(mx_scale=tile_slice(sb1, (8, 112), (step, 0))),
                        )
                        y1 = matmul(
                            y1, left, right, init=(step == 0), mx_mode=True, unit_flag=dt.int32(3 if step == 9 else 2)
                        )
            mem_copy(
                from_tensor(
                    comb_scr,
                    dt.float32,
                    make_layout((rows, 112), stride=(QKV_WIDTH, 1)),
                    offset=(sp * rows * QKV_WIDTH + nt * 112) * 4,
                    data_format="nd",
                ),
                y1[:rows, None],
                options=copy_options(unit_flag=3),
            )
            if d.const_expr(indexed):
                # Publish all split-K outputs at the same FIXPIPE rendezvous.
                aw = Buffer(MemLoc.L1, dt.bfloat16, make_layout((16, 320)))
                bw = Buffer(MemLoc.L1, dt.bfloat16, make_layout((16, 320)))
                ax = Buffer(MemLoc.L0A, dt.bfloat16, make_layout((16, 160)))
                bx = Buffer(MemLoc.L0B, dt.bfloat16, make_layout((16, 160)))
                accw = Buffer(MemLoc.L0C, dt.float32, make_layout((16, 16)))
                if (not d.const_expr(dynamic_index)) or (do_index != 0):
                    wk = core // 2
                    wn = core % 2
                    mem_copy(aw[:rows, None], tile_slice(h_bf16, (rows, 320), (0, wk)))
                    mem_copy(bw, tile_slice(iw_nz, (16, 320), (wn, wk)), options=copy_options(l2_cache_ctl=4))
                    yw = from_tensor(accw, dt.float32, make_layout((16, 16)))
                    for kw in d.range(2, unroll=2):
                        mem_copy(ax, tile_slice(aw, (16, 160), (0, kw)))
                        mem_copy(bx, tile_slice(bw, (16, 160), (0, kw)))
                        yw = matmul(yw, ax, bx, init=(kw == 0), unit_flag=dt.int32(3 if kw == 1 else 2))
                    mem_copy(
                        w_part[wk * rows : (wk + 1) * rows, wn * 16 : wn * 16 + 16],
                        yw[:rows, None],
                        options=copy_options(unit_flag=3),
                    )
        sync_s1.arrive(PIPE.FIXPIPE)
        cube_pipe_barrier(PIPE.ALL)
        onchip_rewind()
        bridge_i = (
            RingBuffer(MemLoc.UB, dt.bfloat16, make_layout((16, 128)), depth=1)
            if d.const_expr(indexed and not dynamic_index)
            else None
        )

        bridge2 = RingBuffer(MemLoc.UB, dt.bfloat16, make_layout((16, 128)), depth=1)

        if is_aic():
            a2 = Buffer(MemLoc.L1, dt.float8_e4m3fn, make_layout((16, Q_A_WIDTH)))
            sa2 = Buffer(MemLoc.L1, dt.float8_e8m0, make_layout((40, 16))).permute(1, 0)
            b2 = Buffer(MemLoc.L1, dt.float8_e4m3fn, make_layout((128, Q_A_WIDTH)))
            sb2 = Buffer(MemLoc.L1, dt.float8_e8m0, make_layout((40, 128)))
            aa2 = RingBuffer(MemLoc.L0A, dt.float8_e4m3fn, make_layout((16, 256)), depth=2)
            bb2 = RingBuffer(MemLoc.L0B, dt.float8_e4m3fn, make_layout((128, 256)), depth=2)
            acc2 = Buffer(MemLoc.L0C, dt.float32, make_layout((16, 128)))
            acci = None

            if d.const_expr(indexed):
                # Head-local NZ. The scale tensor has one byte per 32 K elements.
                bi = Buffer(MemLoc.L1, dt.float8_e4m3fn, make_layout((128, Q_A_WIDTH)))
                sbi = Buffer(MemLoc.L1, dt.float8_e8m0, make_layout((40, 128)))
                acci = Buffer(MemLoc.L0C, dt.float32, make_layout((16, 128)))
                if d.const_expr(dynamic_index):
                    # Unconditional Q_B prefetch BEFORE sync_qnorm.wait so b2/sb2 has a single
                    # unconditional MTE2 producer (no conditional buf_id lock mismatch).
                    src_qb = from_tensor(w_qb_nz, dt.uint8, make_layout((128 * Q_A_WIDTH,)), offset=core * 128 * Q_A_WIDTH)
                    mem_copy(
                        from_tensor(b2, dt.uint8, make_layout((128 * Q_A_WIDTH,)), data_format="nd"),
                        src_qb,
                        options=copy_options(l2_cache_ctl=4),
                    )
                    mem_copy(
                        sb2.permute(1, 0),
                        tile_slice(ws_qb.view(dtype=dt.float8_e8m0), (128, 40), (core, 0)),
                        options=copy_options(l2_cache_ctl=4),
                    )
                else:
                    ib = from_tensor(iq_nz, dt.uint8, make_layout((128 * Q_A_WIDTH,)), offset=core * 128 * Q_A_WIDTH)
                    mem_copy(
                        from_tensor(bi, dt.uint8, make_layout((128 * Q_A_WIDTH,)), data_format="nd"),
                        ib,
                        options=copy_options(l2_cache_ctl=4),
                    )
                    mem_copy(
                        sbi.permute(1, 0),
                        tile_slice(iq_sf.view(dtype=dt.float8_e8m0), (128, 40), (core, 0)),
                        options=copy_options(l2_cache_ctl=4),
                    )

            if d.const_expr(not indexed):
                src_qb = from_tensor(w_qb_nz, dt.uint8, make_layout((128 * Q_A_WIDTH,)), offset=core * 128 * Q_A_WIDTH)
                mem_copy(
                    from_tensor(b2, dt.uint8, make_layout((128 * Q_A_WIDTH,)), data_format="nd"),
                    src_qb,
                    options=copy_options(l2_cache_ctl=4),
                )
                mem_copy(
                    sb2.permute(1, 0),
                    tile_slice(ws_qb.view(dtype=dt.float8_e8m0), (128, 40), (core, 0)),
                    options=copy_options(l2_cache_ctl=4),
                )

            sync_qnorm.wait(PIPE.S)
            mem_copy(a2[:rows, None], q_quant)
            mem_copy(
                sa2[:rows, None],
                from_tensor(q_scale_pad, dt.float8_e8m0, make_layout((rows, 40), stride=(64, 1)), data_format="nd"),
            )

            if d.const_expr(indexed):
                if (not d.const_expr(dynamic_index)) or (do_index != 0):
                    if d.const_expr(dynamic_index):
                        ib = from_tensor(iq_nz, dt.uint8, make_layout((128 * Q_A_WIDTH,)), offset=core * 128 * Q_A_WIDTH)
                        mem_copy(
                            from_tensor(bi, dt.uint8, make_layout((128 * Q_A_WIDTH,)), data_format="nd"),
                            ib,
                            options=copy_options(l2_cache_ctl=4),
                        )
                        mem_copy(
                            sbi.permute(1, 0),
                            tile_slice(iq_sf.view(dtype=dt.float8_e8m0), (128, 40), (core, 0)),
                            options=copy_options(l2_cache_ctl=4),
                        )
                    else:
                        src_qb = from_tensor(w_qb_nz, dt.uint8, make_layout((128 * Q_A_WIDTH,)), offset=core * 128 * Q_A_WIDTH)
                        mem_copy(
                            from_tensor(b2, dt.uint8, make_layout((128 * Q_A_WIDTH,)), data_format="nd"),
                            src_qb,
                            options=copy_options(l2_cache_ctl=4),
                        )
                        mem_copy(
                            sb2.permute(1, 0),
                            tile_slice(ws_qb.view(dtype=dt.float8_e8m0), (128, 40), (core, 0)),
                            options=copy_options(l2_cache_ctl=4),
                        )
                    # The two Q-B projections share a single Q and scale read into L1.
                    yi = from_tensor(acci, dt.float32, make_layout((16, 128)))
                    for kb in d.range(5, unroll=5):
                        ai, wi = aa2.next_write(), bb2.next_write()
                        mem_copy(
                            ai,
                            tile_slice(a2, (16, 256), (0, kb)),
                            options=copy_options(mx_scale=tile_slice(sa2, (16, 8), (0, kb))),
                        )
                        mem_copy(
                            wi,
                            tile_slice(bi, (128, 256), (0, kb)),
                            options=copy_options(mx_scale=tile_slice(sbi, (8, 128), (kb, 0))),
                        )
                        if d.const_expr(dynamic_index):
                            yi = matmul(yi, ai, wi, init=(kb == 0), mx_mode=True)
                        else:
                            yi = matmul(yi, ai, wi, init=(kb == 0), mx_mode=True, unit_flag=dt.int32(3 if kb == 4 else 2))
                    if d.const_expr(not dynamic_index):
                        mem_copy(bridge_i.next_write(), yi, options=copy_options(unit_flag=3))

            y2 = from_tensor(acc2, dt.float32, make_layout((16, 128)))
            for s in d.range(5, unroll=5):
                left, right = aa2.next_write(), bb2.next_write()
                mem_copy(
                    left,
                    tile_slice(a2, (16, 256), (0, s)),
                    options=copy_options(mx_scale=tile_slice(sa2, (16, 8), (0, s))),
                )
                mem_copy(
                    right,
                    tile_slice(b2, (128, 256), (0, s)),
                    options=copy_options(mx_scale=tile_slice(sb2, (8, 128), (s, 0))),
                )
                y2 = matmul(y2, left, right, init=(s == 0), mx_mode=True, unit_flag=dt.int32(3 if s == 4 else 2))
            if d.const_expr(indexed and dynamic_index):
                dest_shared = bridge2.next_write()
                if do_index != 0:
                    mem_copy(dest_shared, from_tensor(acci, dt.float32, make_layout((16, 128))), options=copy_options(dst_subblock=0))
                    mem_copy(dest_shared, y2, options=copy_options(unit_flag=3, dst_subblock=1))
                else:
                    mem_copy(dest_shared, y2, options=copy_options(unit_flag=3, dst_subblock=1))
            elif d.const_expr(indexed):
                # AIV0 handles Indexer MXFP4 while AIV1 rotates and writes the main Q.
                mem_copy(bridge2.next_write(), y2, options=copy_options(unit_flag=3, dst_subblock=1))
            else:
                mem_copy(bridge2.next_write(), y2, options=copy_options(unit_flag=3))

        if is_aiv():
            saved_ctrl = get_ctrl()
            set_ctrl(saved_ctrl & ~((1 << 60) | (1 << 48)))

            c_ub = Buffer(MemLoc.UB, dt.float32, make_layout((rows * 64,)))
            s_ub = Buffer(MemLoc.UB, dt.float32, make_layout((rows * 64,)))
            if d.const_expr(indexed):
                if d.const_expr(dynamic_index):
                    if (sub == 0 and do_index != 0) or (sub == 1 and core % 4 == 3):
                        mem_copy(c_ub, cos.reshape(rows * 64))
                        mem_copy(s_ub, sin.reshape(rows * 64))
                else:
                    if sub == 0 or core % 4 == 3:
                        mem_copy(c_ub, cos.reshape(rows * 64))
                        mem_copy(s_ub, sin.reshape(rows * 64))
            elif sub == 0 and core % 4 == 3:
                mem_copy(c_ub, cos.reshape(rows * 64))
                mem_copy(s_ub, sin.reshape(rows * 64))

            q_x = Buffer(MemLoc.UB, dt.bfloat16, make_layout((Q_A_WIDTH,)))
            q_g = Buffer(MemLoc.UB, dt.bfloat16, make_layout((Q_A_WIDTH,)))
            q_f = Buffer(MemLoc.UB, dt.float32, make_layout((Q_A_WIDTH,)))
            q_f2 = Buffer(MemLoc.UB, dt.float32, make_layout((Q_A_WIDTH,)))
            q_o = Buffer(MemLoc.UB, dt.uint8, make_layout((Q_A_WIDTH,)))
            q_rec = Buffer(MemLoc.UB, dt.uint16, make_layout((128,)))
            q_sc = Buffer(MemLoc.UB, dt.uint8, make_layout((256,)))
            q_sc256 = Buffer(MemLoc.UB, dt.uint8, make_layout((256,)))

            kv_x = Buffer(MemLoc.UB, dt.bfloat16, make_layout((SWA_KV_WIDTH,)))
            kv_g = Buffer(MemLoc.UB, dt.bfloat16, make_layout((SWA_KV_WIDTH,)))
            kv_c = Buffer(MemLoc.UB, dt.float32, make_layout((128,)))
            kv_s = Buffer(MemLoc.UB, dt.float32, make_layout((128,)))
            kv_f = Buffer(MemLoc.UB, dt.float32, make_layout((576,)))
            kv_f2 = Buffer(MemLoc.UB, dt.float32, make_layout((SWA_KV_WIDTH,)))
            kv_out = Buffer(MemLoc.UB, dt.uint8, make_layout((576,)))
            kv_rec = Buffer(MemLoc.UB, dt.uint16, make_layout((64,)))
            kv_sc = Buffer(MemLoc.UB, dt.uint16, make_layout((256,)))

            if sub == 0 and core < rows:
                mem_copy(q_g, q_gamma)
            if sub == 1 and core < rows:
                mem_copy(kv_g, kv_gamma)
                mem_copy(kv_c[:64], cos[core : core + 1, 0:64].reshape(64))
                mem_copy(kv_s[:64], sin[core : core + 1, 0:64].reshape(64))
            vec_pipe_barrier(PIPE.ALL)

            sync_s1.wait(PIPE.S)

            if sub == 0 and core < rows:
                mem_copy(
                    q_f,
                    from_tensor(
                        comb_scr, dt.float32, make_layout((Q_A_WIDTH,)), offset=(core * QKV_WIDTH) * 4, data_format="nd"
                    ),
                )
                mem_copy(
                    q_f2,
                    from_tensor(
                        comb_scr,
                        dt.float32,
                        make_layout((Q_A_WIDTH,)),
                        offset=((rows + core) * QKV_WIDTH) * 4,
                        data_format="nd",
                    ),
                )
                vec_pipe_barrier(PIPE.ALL)
                with vf(mode="simd"):
                    fm32 = reg.full_mask()
                    m16 = reg.create_mask("all", elem_bits=16)
                    m8 = reg.create_mask("all", elem_bits=8)
                    vl8u = reg.create_mask("vl8", elem_bits=16)
                    acc = reg.vdups(dt.float32(0.0), dtype=dt.float32)
                    for c in d.range(0, Q_A_WIDTH, 64, unroll=5):
                        xf = reg.vcast(
                            reg.vcast(
                                reg.vadd(reg.vload(q_f, c), reg.vload(q_f2, c), mask=fm32),
                                dt.bfloat16,
                                mask=fm32,
                                rounding=RoundingMode.RN,
                            ),
                            dt.float32,
                            mask=fm32,
                        )
                        reg.vstore(q_f, c, xf, fm32)
                        acc = reg.vadd(acc, reg.vmul(xf, xf, mask=fm32), mask=fm32)
                    sq_sum = reg.vreduce_sum(acc, mask=fm32)
                    mean_sq = reg.vadds(reg.vmuls(sq_sum, dt.float32(1.0 / Q_A_WIDTH), mask=fm32), q_eps, mask=fm32)
                    one_v = reg.vdups(dt.float32(1.0), dtype=dt.float32)
                    rstd_v = reg.vdiv(one_v, reg.vsqrt(mean_sq, mask=fm32), mask=fm32)
                    squared = reg.vmul(rstd_v, rstd_v, mask=fm32)
                    err = reg.vmula(reg.vmuls(squared, dt.float32(-1.0), mask=fm32), rstd_v, rstd_v, mask=fm32)
                    neg = reg.vmuls(mean_sq, dt.float32(-1.0), mask=fm32)
                    residual = reg.vmula(one_v, neg, squared, mask=fm32)
                    residual = reg.vmula(residual, neg, err, mask=fm32)
                    rstd_v = reg.vmula(rstd_v, reg.vmuls(rstd_v, dt.float32(0.5), mask=fm32), residual, mask=fm32)
                    rstd_b = reg.vdup(rstd_v, mask=fm32)
                    reg.vmem_bar(mode="vst_vld")
                    for c in d.range(0, Q_A_WIDTH, 64, unroll=5):
                        xf = reg.vload(q_f, c)
                        gf = reg.vcast(
                            reg.vload_unpack(q_g, c, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=fm32
                        )
                        yn = reg.vmul(reg.vmul(xf, rstd_b, mask=fm32), gf, mask=fm32)
                        reg.vstore_pack(
                            q_x,
                            c,
                            reg.vcast(yn, dt.bfloat16, mask=fm32, rounding=RoundingMode.RN),
                            fm32,
                            pack_mode=reg.PackMode.B32_TO_B16,
                        )
                    reg.vmem_bar(mode="vst_vld")
                    abs_mask = reg.vdups(0x7FFF, dt.uint16, mask=m16)
                    carry = reg.vdups(31, dt.uint16, mask=m16)
                    bias = reg.vdups(8, dt.uint16, mask=m16)
                    c254 = reg.vdups(254, dt.uint16, mask=m16)
                    min_a = reg.vdups(1.0e-4, dt.bfloat16, mask=m16)
                    for chunk in d.range(5, unroll=5):
                        x0, x1 = reg.vload_deinterleave(q_x, chunk * 256)
                        a0 = reg.vbitwise_and(reg.vreinterpret(x0, dt.uint16), abs_mask, mask=m16)
                        a1 = reg.vbitwise_and(reg.vreinterpret(x1, dt.uint16), abs_mask, mask=m16)
                        mv = reg.vmax(a0, a1, mask=m16)
                        gm = reg.vreduce_max_datablock(mv, mask=m16)
                        peak = reg.vmax(gm, reg.vreinterpret(min_a, dt.uint16), mask=m16)
                        if d.const_expr(scale_alg == 0):
                            biased = reg.vshr(peak, 7, mask=m16)
                        else:
                            biased = reg.vshr(reg.vadd(peak, carry, mask=m16), 7, mask=m16)
                        exp_ceil = reg.vsub(biased, bias, mask=m16)
                        rev = reg.vshl(reg.vsub(c254, exp_ceil, mask=m16), 7, mask=m16)
                        reg.vstore_pack(q_sc256, chunk * 32, exp_ceil, vl8u, pack_mode=reg.PackMode.B16_TO_B8)
                        if d.const_expr(indexed):
                            lane = reg.varange(dt.uint16(0), dt.uint16)
                            mul = reg.vreinterpret(reg.vgather_reg(rev, reg.vshr(lane, 4, mask=m16)), dt.bfloat16)
                            ev = reg.vmul(x0, mul, mask=m16)
                            od = reg.vmul(x1, mul, mask=m16)
                            qa = reg.vcast(
                                reg.vcast(ev, dt.float32, mask=m16, reg_layout=reg.RegLayout.ZERO),
                                dt.float8_e4m3fn,
                                mask=fm32,
                                reg_layout=reg.RegLayout.ZERO,
                                saturate=True,
                            )
                            qb = reg.vcast(
                                reg.vcast(od, dt.float32, mask=m16, reg_layout=reg.RegLayout.ZERO),
                                dt.float8_e4m3fn,
                                mask=fm32,
                                reg_layout=reg.RegLayout.ONE,
                                saturate=True,
                            )
                            qc = reg.vcast(
                                reg.vcast(ev, dt.float32, mask=m16, reg_layout=reg.RegLayout.ONE),
                                dt.float8_e4m3fn,
                                mask=fm32,
                                reg_layout=reg.RegLayout.TWO,
                                saturate=True,
                            )
                            qd = reg.vcast(
                                reg.vcast(od, dt.float32, mask=m16, reg_layout=reg.RegLayout.ONE),
                                dt.float8_e4m3fn,
                                mask=fm32,
                                reg_layout=reg.RegLayout.THREE,
                                saturate=True,
                            )
                            ab = reg.vbitwise_or(
                                reg.vreinterpret(qa, dt.uint8), reg.vreinterpret(qb, dt.uint8), mask=m8
                            )
                            cd = reg.vbitwise_or(
                                reg.vreinterpret(qc, dt.uint8), reg.vreinterpret(qd, dt.uint8), mask=m8
                            )
                            reg.vstore(q_o, chunk * 256, reg.vbitwise_or(ab, cd, mask=m8), m8)
                        else:
                            reg.vstore(q_rec, chunk * 16, rev, vl8u)
                    reg.vmem_bar(mode="vst_vld")
                    raw_sc = reg.vload(q_sc256, 0)
                    idx8 = reg.varange(dt.uint8(0), dt.uint8)
                    g8 = reg.vbitwise_or(
                        reg.vshl(reg.vbitwise_and(idx8, reg.vdups(0x38, dt.uint8, mask=m8), mask=m8), 2, mask=m8),
                        reg.vbitwise_and(idx8, reg.vdups(7, dt.uint8, mask=m8), mask=m8),
                        mask=m8,
                    )
                    reg.vstore(q_sc, 0, reg.vgather_reg(raw_sc, g8), m8)
                    if d.const_expr(not indexed):
                        reg.vmem_bar(mode="vst_vld")
                        for chunk in d.range(5, unroll=5):
                            ev, od = reg.vload_deinterleave(q_x, chunk * 256)
                            sc_b = reg.vload_broadcast(q_rec, chunk * 16, mode="datablock")
                            mul = reg.vreinterpret(sc_b, dt.bfloat16)
                            ev = reg.vmul(ev, mul, mask=m16)
                            od = reg.vmul(od, mul, mask=m16)
                            qa = reg.vcast(
                                reg.vcast(ev, dt.float32, mask=m16, reg_layout=reg.RegLayout.ZERO),
                                dt.float8_e4m3fn,
                                mask=fm32,
                                reg_layout=reg.RegLayout.ZERO,
                                saturate=True,
                            )
                            qb = reg.vcast(
                                reg.vcast(od, dt.float32, mask=m16, reg_layout=reg.RegLayout.ZERO),
                                dt.float8_e4m3fn,
                                mask=fm32,
                                reg_layout=reg.RegLayout.ONE,
                                saturate=True,
                            )
                            qc = reg.vcast(
                                reg.vcast(ev, dt.float32, mask=m16, reg_layout=reg.RegLayout.ONE),
                                dt.float8_e4m3fn,
                                mask=fm32,
                                reg_layout=reg.RegLayout.TWO,
                                saturate=True,
                            )
                            qd = reg.vcast(
                                reg.vcast(od, dt.float32, mask=m16, reg_layout=reg.RegLayout.ONE),
                                dt.float8_e4m3fn,
                                mask=fm32,
                                reg_layout=reg.RegLayout.THREE,
                                saturate=True,
                            )
                            ab = reg.vbitwise_or(
                                reg.vreinterpret(qa, dt.uint8), reg.vreinterpret(qb, dt.uint8), mask=m8
                            )
                            cd = reg.vbitwise_or(
                                reg.vreinterpret(qc, dt.uint8), reg.vreinterpret(qd, dt.uint8), mask=m8
                            )
                            reg.vstore(q_o, chunk * 256, reg.vbitwise_or(ab, cd, mask=m8), m8)
                vec_pipe_barrier(PIPE.ALL)
                mem_copy(
                    q_quant[core : core + 1, 0:Q_A_WIDTH].reshape(Q_A_WIDTH),
                    from_tensor(q_o, dt.float8_e4m3fn, make_layout((Q_A_WIDTH,))),
                )
                mem_copy(q_scale_pad[core : core + 1, 0:64].reshape(64), q_sc[:64])
                if d.const_expr(emit_bf16):
                    mem_copy(q_norm[core : core + 1, 0:Q_A_WIDTH].reshape(Q_A_WIDTH), q_x)

            vec_pipe_barrier(PIPE.ALL)
            sync_qnorm.arrive(PIPE.MTE3)

            if sub == 1 and core < rows:
                slot = scalar.load_bypass(slots.ptr(core))
                if slot >= 0:
                    mem_copy(
                        kv_f[:SWA_KV_WIDTH],
                        from_tensor(
                            comb_scr,
                            dt.float32,
                            make_layout((SWA_KV_WIDTH,)),
                            offset=(core * QKV_WIDTH + Q_A_WIDTH) * 4,
                            data_format="nd",
                        ),
                    )
                    mem_copy(
                        kv_f2,
                        from_tensor(
                            comb_scr,
                            dt.float32,
                            make_layout((SWA_KV_WIDTH,)),
                            offset=((rows + core) * QKV_WIDTH + Q_A_WIDTH) * 4,
                            data_format="nd",
                        ),
                    )
                    vec_pipe_barrier(PIPE.ALL)
                    with vf(mode="simd"):
                        fm32 = reg.full_mask()
                        m16 = reg.create_mask("all", elem_bits=16)
                        vl16u = reg.create_mask("vl16", elem_bits=16)
                        m8 = reg.create_mask("all", elem_bits=8)
                        acc = reg.vdups(dt.float32(0.0), dtype=dt.float32)
                        for c in d.range(0, SWA_KV_WIDTH, 64, unroll=8):
                            xf = reg.vcast(
                                reg.vcast(
                                    reg.vadd(reg.vload(kv_f, c), reg.vload(kv_f2, c), mask=fm32),
                                    dt.bfloat16,
                                    mask=fm32,
                                    rounding=RoundingMode.RN,
                                ),
                                dt.float32,
                                mask=fm32,
                            )
                            reg.vstore(kv_f, c, xf, fm32)
                            acc = reg.vadd(acc, reg.vmul(xf, xf, mask=fm32), mask=fm32)
                        sq_sum = reg.vreduce_sum(acc, mask=fm32)
                        mean_sq = reg.vadds(
                            reg.vmuls(sq_sum, dt.float32(1.0 / SWA_KV_WIDTH), mask=fm32), kv_eps, mask=fm32
                        )
                        one_v = reg.vdups(dt.float32(1.0), dtype=dt.float32)
                        rstd_v = reg.vdiv(one_v, reg.vsqrt(mean_sq, mask=fm32), mask=fm32)
                        squared = reg.vmul(rstd_v, rstd_v, mask=fm32)
                        err = reg.vmula(reg.vmuls(squared, dt.float32(-1.0), mask=fm32), rstd_v, rstd_v, mask=fm32)
                        neg = reg.vmuls(mean_sq, dt.float32(-1.0), mask=fm32)
                        residual = reg.vmula(one_v, neg, squared, mask=fm32)
                        residual = reg.vmula(residual, neg, err, mask=fm32)
                        rstd_v = reg.vmula(rstd_v, reg.vmuls(rstd_v, dt.float32(0.5), mask=fm32), residual, mask=fm32)
                        rstd_b = reg.vdup(rstd_v, mask=fm32)
                        reg.vmem_bar(mode="vst_vld")
                        for c in d.range(0, SWA_KV_WIDTH, 64, unroll=8):
                            xf = reg.vload(kv_f, c)
                            gf = reg.vcast(
                                reg.vload_unpack(kv_g, c, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=fm32
                            )
                            yn = reg.vmul(reg.vmul(xf, rstd_b, mask=fm32), gf, mask=fm32)
                            reg.vstore_pack(
                                kv_x,
                                c,
                                reg.vcast(yn, dt.bfloat16, mask=fm32, rounding=RoundingMode.RN),
                                fm32,
                                pack_mode=reg.PackMode.B32_TO_B16,
                            )
                        reg.vmem_bar(mode="vst_vld")
                        xu = reg.vload_unpack(kv_x, 448, unpack_mode=reg.UnpackMode.B16_TO_B32)
                        reg.vstore(kv_f, 448, reg.vcast(xu, dt.float32, mask=fm32), fm32)
                        reg.vmem_bar(mode="vst_vld")
                        even, odd = reg.vload_deinterleave(kv_f, 448)
                        cos_e, _ = reg.vload_deinterleave(kv_c, 0)
                        sin_e, _ = reg.vload_deinterleave(kv_s, 0)
                        new_e = reg.vsub(reg.vmul(even, cos_e, mask=fm32), reg.vmul(odd, sin_e, mask=fm32), mask=fm32)
                        new_o = reg.vadd(reg.vmul(odd, cos_e, mask=fm32), reg.vmul(even, sin_e, mask=fm32), mask=fm32)
                        merged, _ = reg.vinterleave(new_e, new_o)
                        reg.vstore_pack(
                            kv_x,
                            448,
                            reg.vcast(merged, dt.bfloat16, mask=fm32, rounding=RoundingMode.RN),
                            fm32,
                            pack_mode=reg.PackMode.B32_TO_B16,
                        )
                        reg.vmem_bar(mode="vst_vld")
                        abs_mask = reg.vdups(0x7FFF, dt.uint16, mask=m16)
                        carry = reg.vdups(31, dt.uint16, mask=m16)
                        bias = reg.vdups(8, dt.uint16, mask=m16)
                        c254 = reg.vdups(254, dt.uint16, mask=m16)
                        min_a = reg.vdups(1.0e-4, dt.bfloat16, mask=m16)
                        for chunk in d.range(2, unroll=2):
                            x0, x1 = reg.vload_deinterleave(kv_x, chunk * 256)
                            a0 = reg.vbitwise_and(reg.vreinterpret(x0, dt.uint16), abs_mask, mask=m16)
                            a1 = reg.vbitwise_and(reg.vreinterpret(x1, dt.uint16), abs_mask, mask=m16)
                            mv = reg.vmax(a0, a1, mask=m16)
                            gm = reg.vreduce_max_datablock(mv, mask=m16)
                            peak = reg.vmax(gm, reg.vreinterpret(min_a, dt.uint16), mask=m16)
                            biased = reg.vshr(reg.vadd(peak, carry, mask=m16), 7, mask=m16)
                            exp_ceil = reg.vsub(biased, bias, mask=m16)
                            sbf = reg.vshl(exp_ceil, 7, mask=m16)
                            dup_s, _ = reg.vinterleave(sbf, sbf)
                            reg.vstore(kv_sc, chunk * 16, dup_s, vl16u)
                            rev = reg.vshl(reg.vsub(c254, exp_ceil, mask=m16), 7, mask=m16)
                            reg.vstore(kv_rec, chunk * 16, rev, vl16u)
                        reg.vmem_bar(mode="vst_vld")
                        for chunk in d.range(2, unroll=2):
                            ev, od = reg.vload_deinterleave(kv_x, chunk * 256)
                            sc_b = reg.vload_broadcast(kv_rec, chunk * 16, mode="datablock")
                            mul = reg.vreinterpret(sc_b, dt.bfloat16)
                            ev = reg.vmul(ev, mul, mask=m16)
                            od = reg.vmul(od, mul, mask=m16)
                            qa = reg.vcast(
                                reg.vcast(ev, dt.float32, mask=m16, reg_layout=reg.RegLayout.ZERO),
                                dt.float8_e4m3fn,
                                mask=fm32,
                                reg_layout=reg.RegLayout.ZERO,
                                saturate=True,
                            )
                            qb = reg.vcast(
                                reg.vcast(od, dt.float32, mask=m16, reg_layout=reg.RegLayout.ZERO),
                                dt.float8_e4m3fn,
                                mask=fm32,
                                reg_layout=reg.RegLayout.ONE,
                                saturate=True,
                            )
                            qc = reg.vcast(
                                reg.vcast(ev, dt.float32, mask=m16, reg_layout=reg.RegLayout.ONE),
                                dt.float8_e4m3fn,
                                mask=fm32,
                                reg_layout=reg.RegLayout.TWO,
                                saturate=True,
                            )
                            qd = reg.vcast(
                                reg.vcast(od, dt.float32, mask=m16, reg_layout=reg.RegLayout.ONE),
                                dt.float8_e4m3fn,
                                mask=fm32,
                                reg_layout=reg.RegLayout.THREE,
                                saturate=True,
                            )
                            ab = reg.vbitwise_or(
                                reg.vreinterpret(qa, dt.uint8), reg.vreinterpret(qb, dt.uint8), mask=m8
                            )
                            cd = reg.vbitwise_or(
                                reg.vreinterpret(qc, dt.uint8), reg.vreinterpret(qd, dt.uint8), mask=m8
                            )
                            reg.vstore(kv_out, chunk * 256, reg.vbitwise_or(ab, cd, mask=m8), m8)
                        scales, _ = reg.vload_deinterleave(kv_sc, 0)
                        sc_out = from_tensor(kv_out, dt.uint16, make_layout((288,)))
                        reg.vstore(sc_out, 256, scales, vl16u)
                        reg.vmem_bar(mode="vst_vld")
                    vec_pipe_barrier(PIPE.ALL)
                    start = slot * SWA_ROW_UNITS + (slot // SWA_BLOCK_TOKENS) * gap_u32
                    mem_copy(cache[start : start + SWA_ROW_UNITS, 0:32].reshape(SWA_ROW_BYTES), kv_out[:SWA_ROW_BYTES])
                    vec_pipe_barrier(PIPE.MTE3)

            if d.const_expr(indexed):
                if ((not d.const_expr(dynamic_index)) or (do_index != 0)) and sub == 1 and core >= 8 and core < 11:
                    # Two consecutive rows occupy one FP32 vector.
                    band = core - 8
                    parts = Buffer(MemLoc.UB, dt.float32, make_layout((16, 64)))
                    sum_pair = Buffer(MemLoc.UB, dt.float32, make_layout((64,)))
                    panel = from_tensor(
                        w_part,
                        dt.float32,
                        make_layout((16, 64), stride=(rows * 32, 1)),
                        offset=band * 256,
                        data_format="nd",
                    )
                    mem_copy(parts, panel)
                    vec_pipe_barrier(PIPE.ALL)
                    with vf(mode="simd"):
                        fm = reg.full_mask()
                        total = reg.vload(parts, 0)
                        for k in d.range_constexpr(1, 16):
                            total = reg.vadd(total, reg.vload(parts, k * 64), mask=fm)
                        rounded = reg.vcast(total, dt.bfloat16, mask=fm, rounding=RoundingMode.RN)
                        weight = reg.vmuls(reg.vcast(rounded, dt.float32, mask=fm), dt.float32(0.015625), mask=fm)
                        reg.vstore(sum_pair, 0, weight, fm)
                    vec_pipe_barrier(PIPE.ALL)
                    mem_copy(iw_out[band * 2 : band * 2 + 2, 0:32].reshape(64), sum_pair)

            if d.const_expr(indexed and dynamic_index):
                t2_dyn = bridge2.next_read()
                if sub == 0:
                    if do_index != 0:
                        ix = Buffer(MemLoc.UB, dt.uint8, make_layout((rows, 64)))
                        scale_ub = Buffer(MemLoc.UB, dt.uint8, make_layout((256,)))
                        packed_ub = Buffer(MemLoc.UB, dt.uint8, make_layout((256,)))
                        with vf(mode="simd"):
                            fm = reg.full_mask()
                            m16 = reg.create_mask("all", elem_bits=16)
                            m8 = reg.create_mask("all", elem_bits=8)
                            vl8 = reg.create_mask("vl8", elem_bits=16)
                            lane = reg.varange(dt.int32(0), dt.int32)
                            pair_idx = reg.vreinterpret(
                                reg.vbitwise_xor(lane, reg.vdups(1, dt.int32, mask=fm), mask=fm), dt.uint32
                            )
                            parity = reg.vbitwise_and(lane, reg.vdups(1, dt.int32, mask=fm), mask=fm)
                            sign = reg.vselect(
                                reg.vdups(1.0, dt.float32, mask=fm),
                                reg.vdups(-1.0, dt.float32, mask=fm),
                                cond_mask=reg.vne(parity, reg.vdups(0, dt.int32, mask=fm), mask=fm),
                            )
                            for t in d.range(rows, unroll=rows):
                                tail = t * 128 + 64
                                raw = reg.vload_unpack(t2_dyn, tail, unpack_mode=reg.UnpackMode.B16_TO_B32)
                                fp = reg.vcast(raw, dt.float32, mask=fm)
                                pair = reg.vreinterpret(
                                    reg.vgather_reg(reg.vreinterpret(fp, dt.int32), pair_idx), dt.float32
                                )
                                rot = reg.vmul(pair, sign, mask=fm)
                                out = reg.vmadd(
                                    rot, reg.vload(s_ub, t * 64), reg.vmul(fp, reg.vload(c_ub, t * 64), mask=fm), mask=fm
                                )
                                bf = reg.vcast(out, dt.bfloat16, mask=fm, rounding=RoundingMode.RN)
                                reg.vstore_pack(t2_dyn, tail, bf, fm, pack_mode=reg.PackMode.B32_TO_B16)
                            reg.vmem_bar(mode="vst_vld")
                            mask_abs = reg.vdups(0x7FFF, dt.uint16, mask=m16)
                            for j in d.range_constexpr(3):
                                even, odd = reg.vload_deinterleave(t2_dyn, j * 256)
                                a0 = reg.vbitwise_and(reg.vreinterpret(even, dt.uint16), mask_abs, mask=m16)
                                a1 = reg.vbitwise_and(reg.vreinterpret(odd, dt.uint16), mask_abs, mask=m16)
                                peak = reg.vreduce_max_datablock(reg.vmax(a0, a1, mask=m16), mask=m16)
                                # ceil(log2(amax/6)) increments only above a 1.5 significand.
                                biased = reg.vshr(reg.vadd(peak, reg.vdups(63, dt.uint16, mask=m16), mask=m16), 7, mask=m16)
                                g = reg.vmax(biased, reg.vdups(3, dt.uint16, mask=m16), mask=m16)
                                exp = reg.vsub(g, reg.vdups(2, dt.uint16, mask=m16), mask=m16)
                                inv = reg.vshl(reg.vsub(reg.vdups(254, dt.uint16, mask=m16), exp, mask=m16), 7, mask=m16)
                                lane = reg.varange(dt.uint16(0), dt.uint16)
                                mul = reg.vreinterpret(reg.vgather_reg(inv, reg.vshr(lane, 4, mask=m16)), dt.bfloat16)
                                ea = _e2m1(even, mul, m16)
                                ob = _e2m1(odd, mul, m16)
                                packed = reg.vbitwise_or(ea, reg.vshl(ob, 4, mask=m16), mask=m16)
                                reg.vstore_pack(ix, j * 128, packed, m16, pack_mode=reg.PackMode.B16_TO_B8)
                                reg.vstore_pack(scale_ub, j * 32, exp, vl8, pack_mode=reg.PackMode.B16_TO_B8)
                            reg.vmem_bar(mode="vst_vld")
                            idx = reg.varange(dt.uint8(0), dt.uint8)
                            lookup = reg.vbitwise_or(
                                reg.vshl(reg.vbitwise_and(idx, reg.vdups(0x38, dt.uint8, mask=m8), mask=m8), 2, mask=m8),
                                reg.vbitwise_and(idx, reg.vdups(7, dt.uint8, mask=m8), mask=m8),
                                mask=m8,
                            )
                            reg.vstore(packed_ub, 0, reg.vgather_reg(reg.vload(scale_ub, 0), lookup), m8)
                        vec_pipe_barrier(PIPE.ALL)
                        mem_copy(iq_out[0:rows, core * 64 : (core + 1) * 64], ix)
                        scales = from_tensor(packed_ub, dt.uint8, make_layout((rows, 4), stride=(4, 1)))
                        mem_copy(is_out[0:rows, core * 4 : (core + 1) * 4], scales)
                    else:
                        with vf(mode="simd"):
                            m16 = reg.create_mask("all", elem_bits=16)
                            reg.vstore(q_x, 0, reg.vload(t2_dyn, 0), m16)
                else:
                    if core % 4 == 3:
                        with vf(mode="simd"):
                            full = reg.full_mask()
                            m16 = reg.create_mask("all", elem_bits=16)
                            for t in d.range(rows, unroll=rows):
                                idx = t * 128 + 64
                                pair = reg.vload(t2_dyn, idx)
                                even = reg.vcast(pair, dt.float32, mask=m16, reg_layout=reg.RegLayout.ZERO)
                                odd = reg.vcast(pair, dt.float32, mask=m16, reg_layout=reg.RegLayout.ONE)
                                cs = reg.vload(c_ub, t * 64)
                                sn = reg.vload(s_ub, t * 64)
                                co, _ = reg.vdeinterleave(cs, cs)
                                si, _ = reg.vdeinterleave(sn, sn)
                                e = reg.vsub(reg.vmul(even, co, mask=full), reg.vmul(odd, si, mask=full), mask=full)
                                o = reg.vadd(reg.vmul(odd, co, mask=full), reg.vmul(even, si, mask=full), mask=full)
                                merged, _ = reg.vinterleave(e, o)
                                reg.vstore_pack(
                                    t2_dyn,
                                    idx,
                                    reg.vcast(merged, dt.bfloat16, mask=full, rounding=RoundingMode.RN),
                                    full,
                                    pack_mode=reg.PackMode.B32_TO_B16,
                                )
                            reg.vmem_bar(mode="vst_vld")
                        vec_pipe_barrier(PIPE.ALL)
                    mem_copy(q_out[0:rows, core * 128 : (core + 1) * 128], t2_dyn[:rows, None])
                    vec_pipe_barrier(PIPE.MTE3)
                    if d.const_expr(not indexed):
                        if core == 0:
                            for t in d.range(rows, unroll=rows):
                                mem_copy(q_sc[:64], q_scale_pad[t : t + 1, 0:64].reshape(64))
                                vec_pipe_barrier(PIPE.ALL)
                                mem_copy(q_scale[t : t + 1, 0:40].reshape(40), q_sc[:40])
                                vec_pipe_barrier(PIPE.ALL)

            else:
                if d.const_expr(indexed):
                    projected = bridge_i.next_read()
                    if sub == 0:
                        ix = Buffer(MemLoc.UB, dt.uint8, make_layout((rows, 64)))
                        scale_ub = Buffer(MemLoc.UB, dt.uint8, make_layout((256,)))
                        packed_ub = Buffer(MemLoc.UB, dt.uint8, make_layout((256,)))
                        with vf(mode="simd"):
                            fm = reg.full_mask()
                            m16 = reg.create_mask("all", elem_bits=16)
                            m8 = reg.create_mask("all", elem_bits=8)
                            vl8 = reg.create_mask("vl8", elem_bits=16)
                            lane = reg.varange(dt.int32(0), dt.int32)
                            pair_idx = reg.vreinterpret(
                                reg.vbitwise_xor(lane, reg.vdups(1, dt.int32, mask=fm), mask=fm), dt.uint32
                            )
                            parity = reg.vbitwise_and(lane, reg.vdups(1, dt.int32, mask=fm), mask=fm)
                            sign = reg.vselect(
                                reg.vdups(1.0, dt.float32, mask=fm),
                                reg.vdups(-1.0, dt.float32, mask=fm),
                                cond_mask=reg.vne(parity, reg.vdups(0, dt.int32, mask=fm), mask=fm),
                            )
                            for t in d.range(rows, unroll=rows):
                                tail = t * 128 + 64
                                raw = reg.vload_unpack(projected, tail, unpack_mode=reg.UnpackMode.B16_TO_B32)
                                fp = reg.vcast(raw, dt.float32, mask=fm)
                                pair = reg.vreinterpret(
                                    reg.vgather_reg(reg.vreinterpret(fp, dt.int32), pair_idx), dt.float32
                                )
                                rot = reg.vmul(pair, sign, mask=fm)
                                out = reg.vmadd(
                                    rot, reg.vload(s_ub, t * 64), reg.vmul(fp, reg.vload(c_ub, t * 64), mask=fm), mask=fm
                                )
                                bf = reg.vcast(out, dt.bfloat16, mask=fm, rounding=RoundingMode.RN)
                                reg.vstore_pack(projected, tail, bf, fm, pack_mode=reg.PackMode.B32_TO_B16)
                            reg.vmem_bar(mode="vst_vld")
                            mask_abs = reg.vdups(0x7FFF, dt.uint16, mask=m16)
                            for j in d.range_constexpr(3):
                                even, odd = reg.vload_deinterleave(projected, j * 256)
                                a0 = reg.vbitwise_and(reg.vreinterpret(even, dt.uint16), mask_abs, mask=m16)
                                a1 = reg.vbitwise_and(reg.vreinterpret(odd, dt.uint16), mask_abs, mask=m16)
                                peak = reg.vreduce_max_datablock(reg.vmax(a0, a1, mask=m16), mask=m16)
                                # ceil(log2(amax/6)) increments only above a 1.5 significand.
                                biased = reg.vshr(reg.vadd(peak, reg.vdups(63, dt.uint16, mask=m16), mask=m16), 7, mask=m16)
                                g = reg.vmax(biased, reg.vdups(3, dt.uint16, mask=m16), mask=m16)
                                exp = reg.vsub(g, reg.vdups(2, dt.uint16, mask=m16), mask=m16)
                                inv = reg.vshl(reg.vsub(reg.vdups(254, dt.uint16, mask=m16), exp, mask=m16), 7, mask=m16)
                                lane = reg.varange(dt.uint16(0), dt.uint16)
                                mul = reg.vreinterpret(reg.vgather_reg(inv, reg.vshr(lane, 4, mask=m16)), dt.bfloat16)
                                ea = _e2m1(even, mul, m16)
                                ob = _e2m1(odd, mul, m16)
                                packed = reg.vbitwise_or(ea, reg.vshl(ob, 4, mask=m16), mask=m16)
                                reg.vstore_pack(ix, j * 128, packed, m16, pack_mode=reg.PackMode.B16_TO_B8)
                                reg.vstore_pack(scale_ub, j * 32, exp, vl8, pack_mode=reg.PackMode.B16_TO_B8)
                            reg.vmem_bar(mode="vst_vld")
                            idx = reg.varange(dt.uint8(0), dt.uint8)
                            lookup = reg.vbitwise_or(
                                reg.vshl(reg.vbitwise_and(idx, reg.vdups(0x38, dt.uint8, mask=m8), mask=m8), 2, mask=m8),
                                reg.vbitwise_and(idx, reg.vdups(7, dt.uint8, mask=m8), mask=m8),
                                mask=m8,
                            )
                            reg.vstore(packed_ub, 0, reg.vgather_reg(reg.vload(scale_ub, 0), lookup), m8)
                        vec_pipe_barrier(PIPE.ALL)
                        mem_copy(iq_out[0:rows, core * 64 : (core + 1) * 64], ix)
                        scales = from_tensor(packed_ub, dt.uint8, make_layout((rows, 4), stride=(4, 1)))
                        mem_copy(is_out[0:rows, core * 4 : (core + 1) * 4], scales)
                t2_st = bridge2.next_read()
                main_sub = 1 if indexed else 0
                if sub == main_sub:
                    if core % 4 == 3:
                        with vf(mode="simd"):
                            full = reg.full_mask()
                            m16 = reg.create_mask("all", elem_bits=16)
                            for t in d.range(rows, unroll=rows):
                                idx = t * 128 + 64
                                pair = reg.vload(t2_st, idx)
                                even = reg.vcast(pair, dt.float32, mask=m16, reg_layout=reg.RegLayout.ZERO)
                                odd = reg.vcast(pair, dt.float32, mask=m16, reg_layout=reg.RegLayout.ONE)
                                cs = reg.vload(c_ub, t * 64)
                                sn = reg.vload(s_ub, t * 64)
                                co, _ = reg.vdeinterleave(cs, cs)
                                si, _ = reg.vdeinterleave(sn, sn)
                                e = reg.vsub(reg.vmul(even, co, mask=full), reg.vmul(odd, si, mask=full), mask=full)
                                o = reg.vadd(reg.vmul(odd, co, mask=full), reg.vmul(even, si, mask=full), mask=full)
                                merged, _ = reg.vinterleave(e, o)
                                reg.vstore_pack(
                                    t2_st,
                                    idx,
                                    reg.vcast(merged, dt.bfloat16, mask=full, rounding=RoundingMode.RN),
                                    full,
                                    pack_mode=reg.PackMode.B32_TO_B16,
                                )
                            reg.vmem_bar(mode="vst_vld")
                        vec_pipe_barrier(PIPE.ALL)
                    mem_copy(q_out[0:rows, core * 128 : (core + 1) * 128], t2_st[:rows, None])
                    vec_pipe_barrier(PIPE.MTE3)
                    if d.const_expr(not indexed):
                        if core == 0:
                            for t in d.range(rows, unroll=rows):
                                mem_copy(q_sc[:64], q_scale_pad[t : t + 1, 0:64].reshape(64))
                                vec_pipe_barrier(PIPE.ALL)
                                mem_copy(q_scale[t : t + 1, 0:40].reshape(40), q_sc[:40])
                                vec_pipe_barrier(PIPE.ALL)

            set_ctrl(saved_ctrl)

    @kernel(schedmode=1)
    def _neon_qkv_prelude_kernel(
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
    ):
        _qkv_body(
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

    @host
    def _launch(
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
    ):
        _neon_qkv_prelude_kernel[32](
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

    @kernel(schedmode=1)
    def _qkv_with_index_kernel(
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
    ):
        _qkv_body(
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

    @host
    def _launch_indexed(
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
    ):
        _qkv_with_index_kernel[32](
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

    sp = d.TensorSpec
    u_dim = d.Dim("units", min=SWA_ROW_UNITS, max=1 << 33)
    specs = (
        sp((rows, H_DIM), dt.float8_e4m3fn),
        sp((80 * x_sf_stride * 2,), dt.uint8),
        sp((QKV_WIDTH * H_DIM,), dt.uint8),
        sp((32, 112, 80), dt.uint8),
        sp((Q_A_WIDTH,), dt.bfloat16),
        sp((SWA_KV_WIDTH,), dt.bfloat16),
        sp((Q_OUT_WIDTH * Q_A_WIDTH,), dt.uint8),
        sp((Q_OUT_WIDTH, Q_A_WIDTH // 32), dt.uint8),
        sp((rows, 64), dt.float32),
        sp((rows, 64), dt.float32),
        sp((rows,), dt.int64),
        sp((u_dim, 32), dt.uint8),
        sp((2, rows, QKV_WIDTH), dt.float32),
        sp((rows, 64), dt.uint8),
        sp((rows, Q_A_WIDTH), dt.float8_e4m3fn),
        sp((rows, Q_A_WIDTH // 32), dt.uint8),
        sp((rows, Q_A_WIDTH), dt.bfloat16),
        sp((rows, Q_OUT_WIDTH), dt.bfloat16),
        dt.int64,
        dt.float32,
        dt.float32,
    )
    if indexed:
        specs += (
            sp((rows, H_DIM), dt.bfloat16),
            sp((4096 * 1280,), dt.uint8),
            sp((4096, 40), dt.uint8),
            sp((32, H_DIM), dt.bfloat16, storage_format="nz"),
            sp((16 * rows, 32), dt.float32),
            sp((rows, 2048), dt.uint8),
            sp((rows, 128), dt.uint8),
            sp((rows, 32), dt.float32),
        )
        if body_only:
            return _qkv_body, specs
        return d.compile(_launch_indexed, *specs)
    if body_only:
        return _qkv_body, specs
    return d.compile(_launch, *specs)


def get_qkv_prelude_kernel(rows: int, x_sf_stride: int, emit_bf16: bool, scale_alg: int = 1):
    stream_grid(torch.npu.current_stream(), TRACK_F_GRID)
    key = (int(rows), int(x_sf_stride), bool(emit_bf16), int(scale_alg))
    op = _KERNEL_CACHE.get(key)
    if op is None:
        with _KERNEL_LOCK:
            op = _KERNEL_CACHE.get(key)
            if op is None:
                op = compile_qkv_prelude(*key)
                _KERNEL_CACHE[key] = op
    return op


def swa_cache_view_and_gap(cache: torch.Tensor) -> tuple[torch.Tensor, int] | None:
    if cache.device.type != "npu" or cache.element_size() != 1:
        return None
    if cache.ndim == 3:
        if cache.shape[1:] != (SWA_BLOCK_TOKENS, SWA_ROW_BYTES):
            return None
    elif cache.ndim == 4:
        if cache.shape[1:] != (SWA_BLOCK_TOKENS, 1, SWA_ROW_BYTES):
            return None
    else:
        return None
    if cache.stride(1) != SWA_ROW_BYTES or cache.stride(-1) != 1:
        return None
    block_stride = cache.stride(0)
    min_stride = SWA_BLOCK_TOKENS * SWA_ROW_BYTES
    if block_stride < min_stride or (block_stride - min_stride) % 32 != 0:
        return None
    gap_bytes = 0 if cache.is_contiguous() else block_stride - min_stride
    span_bytes = cache.numel() + gap_bytes * (cache.shape[0] - 1)
    if span_bytes % 32 != 0:
        return None
    cache_u8 = cache.view(torch.uint8).as_strided((span_bytes // 32, 32), (32, 1))
    return cache_u8, gap_bytes // 32


@cache
def compile_qb(rows: int):
    assert rows in (5, 6)

    @kernel
    def _qb_rope(x: Tensor, xs: Tensor, w: Tensor, ws: Tensor, cos: Tensor, sin: Tensor, out: Tensor):
        core = dt.int64(get_block_idx())
        sub = get_subblock_id()
        bridge = RingBuffer(MemLoc.UB, dt.bfloat16, make_layout((16, 128)), depth=1)
        if is_aic():
            a = Buffer(MemLoc.L1, dt.float8_e4m3fn, make_layout((16, 1280)))
            b = Buffer(MemLoc.L1, dt.float8_e4m3fn, make_layout((128, 1280)))
            sa = Buffer(MemLoc.L1, dt.float8_e8m0, make_layout((40, 16))).permute(1, 0)
            sb = Buffer(MemLoc.L1, dt.float8_e8m0, make_layout((40, 128)))
            aa = RingBuffer(MemLoc.L0A, dt.float8_e4m3fn, make_layout((16, 256)), depth=2)
            bb = RingBuffer(MemLoc.L0B, dt.float8_e4m3fn, make_layout((128, 256)), depth=2)
            acc = Buffer(MemLoc.L0C, dt.float32, make_layout((16, 128)))
            mem_copy(b, tile_slice(w, (128, 1280), (core, 0)), options=copy_options(l2_cache_ctl=4))
            mem_copy(sb.permute(1, 0), tile_slice(ws.view(dtype=dt.float8_e8m0), (128, 40), (core, 0)))
            mem_copy(a[:rows, None], x)
            mem_copy(sa[:rows, None], xs.view(dtype=dt.float8_e8m0))
            y = from_tensor(acc, dt.float32, make_layout((16, 128)))
            for i in d.range(5, unroll=5):
                left = aa.next_write()
                right = bb.next_write()
                mem_copy(
                    left,
                    tile_slice(a, (16, 256), (0, i)),
                    options=copy_options(mx_scale=tile_slice(sa, (16, 8), (0, i))),
                )
                mem_copy(
                    right,
                    tile_slice(b, (128, 256), (0, i)),
                    options=copy_options(mx_scale=tile_slice(sb, (8, 128), (i, 0))),
                )
                y = matmul(y, left, right, init=(i == 0), mx_mode=True, unit_flag=dt.int32(3 if i == 4 else 2))
            mem_copy(bridge.next_write(), y.convert(dt.bfloat16), options=copy_options(unit_flag=3))
        if is_aiv():
            if sub == 0:
                c = Buffer(MemLoc.UB, dt.float32, make_layout((rows, 64)))
                s = Buffer(MemLoc.UB, dt.float32, make_layout((rows, 64)))
                if core % 4 == 3:
                    mem_copy(c, cos)
                    mem_copy(s, sin)
                tile = bridge.next_read()
                # The last 64 elements of every fourth tile contain the rotary pairs.
                if core % 4 == 3:
                    with vf(mode="simd"):
                        full = reg.full_mask()
                        m16 = reg.create_mask("all", elem_bits=16)
                        for t in d.range(rows, unroll=rows):
                            idx = t * 128 + 64
                            pair = reg.vload(tile, idx)
                            even = reg.vcast(pair, dt.float32, mask=m16, reg_layout=reg.RegLayout.ZERO)
                            odd = reg.vcast(pair, dt.float32, mask=m16, reg_layout=reg.RegLayout.ONE)
                            cs = reg.vload(c, t * 64)
                            sn = reg.vload(s, t * 64)
                            co, _ = reg.vdeinterleave(cs, cs)
                            si, _ = reg.vdeinterleave(sn, sn)
                            e = reg.vsub(reg.vmul(even, co, mask=full), reg.vmul(odd, si, mask=full), mask=full)
                            o = reg.vadd(reg.vmul(odd, co, mask=full), reg.vmul(even, si, mask=full), mask=full)
                            merged, _ = reg.vinterleave(e, o)
                            reg.vstore_pack(
                                tile,
                                idx,
                                reg.vcast(merged, dt.bfloat16, mask=full, rounding=RoundingMode.RN),
                                full,
                                pack_mode=reg.PackMode.B32_TO_B16,
                            )
                mem_copy(out[0:rows, core * 128 : (core + 1) * 128], tile[:rows, None])
            else:
                _ = bridge.next_read()

    @host
    def _launch(x, xs, w, ws, cos, sin, out):
        _qb_rope[32](x, xs, w, ws, cos, sin, out)

    sp = d.TensorSpec
    return d.compile(
        _launch,
        sp((rows, 1280), dt.float8_e4m3fn),
        sp((rows, 40), dt.uint8),
        sp((4096, 1280), dt.float8_e4m3fn),
        sp((4096, 40), dt.uint8),
        sp((rows, 64), dt.float32),
        sp((rows, 64), dt.float32),
        sp((rows, 4096), dt.bfloat16),
    )


def run_qb_rope(
    x: torch.Tensor,
    xs: torch.Tensor,
    weight: torch.Tensor,
    ws: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Project packed MXFP8 Q-A to eight BF16 heads and apply partial RoPE."""
    rows = x.shape[0]
    result = torch.empty((rows, 4096), device=x.device, dtype=torch.bfloat16)
    compile_qb(rows)(
        x.detach(),
        xs.detach().view(rows, 40),
        weight.detach().T,
        ws.detach().transpose(0, 1).view(4096, 40),
        cos.detach().view(rows, 64),
        sin.detach().view(rows, 64),
        result,
    )
    return result.view(rows, 8, 512)


def run_qkv_prelude(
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
    emit_bf16: bool = False,
) -> None:
    """Project five or six rows, write packed SWA pages, and emit BF16 Q.

    Input is [T, 5120] MXFP8. Scale bytes are in TP8 column-major order
    with leading stride 5, 6, or 32. Supply reusable, caller-owned output
    and scratch buffers for ACLGraph capture.
    """
    rows = x_fp8.shape[0]
    if rows not in SUPPORTED_ROWS or scale_stride not in (rows, 32):
        raise ValueError("Unsupported TP8 QKV row count or scale stride")
    get_qkv_prelude_kernel(rows, scale_stride, emit_bf16, scale_alg=0 if rows == 5 else 1)(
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
    )


@cache
def _compile_qnorm_mx6(eps: float, emit_bf16: bool):
    """Compile the standalone six-row RMSNorm with packed E8M0 scales."""

    @kernel(schedmode=1)
    def qnorm(
        x: Tensor,
        gamma: Tensor,
        quant: Tensor,
        scales: Tensor,
        normalized: Tensor,
    ):
        row = dt.int64(get_block_idx())
        saved = get_ctrl()
        set_ctrl(saved & ~((1 << 60) | (1 << 48)))
        inp = Buffer(MemLoc.UB, dt.bfloat16, make_layout((1280,)))
        weight = Buffer(MemLoc.UB, dt.bfloat16, make_layout((1280,)))
        yn = Buffer(MemLoc.UB, dt.bfloat16, make_layout((1280,)))
        out = Buffer(MemLoc.UB, dt.uint8, make_layout((1280,)))
        sf = Buffer(MemLoc.UB, dt.uint8, make_layout((64,)))
        mem_copy(inp, x[row, :])
        mem_copy(weight, gamma)
        vec_pipe_barrier(PIPE.ALL)

        with vf(mode="simd"):
            mask = reg.full_mask()
            u16 = reg.full_mask(elem_bits=16)
            u8 = reg.full_mask(elem_bits=8)
            eight = reg.create_mask("vl8", elem_bits=16)
            acc0 = reg.vdups(0.0, dt.float32)
            acc1 = reg.vdups(0.0, dt.float32)
            acc2 = reg.vdups(0.0, dt.float32)
            acc3 = reg.vdups(0.0, dt.float32)
            for chunk in d.range(5):
                lo = reg.vload(inp, chunk * 256)
                hi = reg.vload(inp, chunk * 256 + 128)
                v0 = reg.vcast(lo, dt.float32, reg_layout=reg.RegLayout.ZERO)
                v1 = reg.vcast(lo, dt.float32, reg_layout=reg.RegLayout.ONE)
                v2 = reg.vcast(hi, dt.float32, reg_layout=reg.RegLayout.ZERO)
                v3 = reg.vcast(hi, dt.float32, reg_layout=reg.RegLayout.ONE)
                acc0 = reg.vmula(acc0, v0, v0, mask=mask)
                acc1 = reg.vmula(acc1, v1, v1, mask=mask)
                acc2 = reg.vmula(acc2, v2, v2, mask=mask)
                acc3 = reg.vmula(acc3, v3, v3, mask=mask)
            summed = reg.vadd(reg.vadd(reg.vadd(acc0, acc1, mask=mask), acc2, mask=mask), acc3, mask=mask)
            mean = reg.vadds(reg.vmuls(reg.vreduce_sum(summed, mask=mask), dt.float32(1 / 1280)), dt.float32(eps))
            one = reg.vdups(1.0, dt.float32)
            initial = reg.vdiv(one, reg.vsqrt(mean, mask=mask), mask=mask)
            squared = reg.vmul(initial, initial, mask=mask)
            error = reg.vmula(reg.vmuls(squared, dt.float32(-1.0)), initial, initial, mask=mask)
            negative_mean = reg.vmuls(mean, dt.float32(-1.0), mask=mask)
            residual = reg.vmula(reg.vmula(one, negative_mean, squared, mask=mask), negative_mean, error, mask=mask)
            factor = reg.vdup(
                reg.vmula(initial, reg.vmuls(initial, dt.float32(0.5)), residual, mask=mask),
                mask=mask,
            )
            for col in d.range(0, 1280, 64):
                v = reg.vcast(reg.vload_unpack(inp, col, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32)
                w = reg.vcast(reg.vload_unpack(weight, col, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32)
                result = reg.vmul(reg.vmul(v, factor, mask=mask), w, mask=mask)
                bf16 = reg.vcast(result, dt.bfloat16, mask=mask, rounding=RoundingMode.RN)
                reg.vstore_pack(yn, col, bf16, mask, pack_mode=reg.PackMode.B32_TO_B16)
            reg.vmem_bar(mode="vst_vld")

            lane = reg.varange(dt.uint16(0), dt.uint16)
            group = reg.vshr(lane, 4, mask=u16)
            abs_mask = reg.vdups(0x7FFF, dt.uint16, mask=u16)
            floor = reg.vreinterpret(reg.vdups(1.0e-4, dt.bfloat16, mask=u16), dt.uint16)
            carry = reg.vdups(31, dt.uint16, mask=u16)
            bias = reg.vdups(8, dt.uint16, mask=u16)
            max_exp = reg.vdups(254, dt.uint16, mask=u16)
            for chunk in d.range(5):
                even, odd = reg.vload_deinterleave(yn, chunk * 256)
                ev = reg.vbitwise_and(reg.vreinterpret(even, dt.uint16), abs_mask, mask=u16)
                od = reg.vbitwise_and(reg.vreinterpret(odd, dt.uint16), abs_mask, mask=u16)
                peak = reg.vmax(reg.vreduce_max_datablock(reg.vmax(ev, od, mask=u16), mask=u16), floor, mask=u16)
                code = reg.vsub(reg.vshr(reg.vadd(peak, carry, mask=u16), 7, mask=u16), bias, mask=u16)
                inverse = reg.vshl(reg.vsub(max_exp, code, mask=u16), 7, mask=u16)
                reg.vstore_pack(sf, chunk * 8, code, eight, pack_mode=reg.PackMode.B16_TO_B8)
                mul = reg.vreinterpret(reg.vgather_reg(inverse, group), dt.bfloat16)
                e = reg.vmul(even, mul, mask=u16)
                o = reg.vmul(odd, mul, mask=u16)
                a = reg.vcast(
                    reg.vcast(e, dt.float32, reg_layout=reg.RegLayout.ZERO),
                    dt.float8_e4m3fn,
                    reg_layout=reg.RegLayout.ZERO,
                    mask=mask,
                    saturate=True,
                )
                b = reg.vcast(
                    reg.vcast(o, dt.float32, reg_layout=reg.RegLayout.ZERO),
                    dt.float8_e4m3fn,
                    reg_layout=reg.RegLayout.ONE,
                    mask=mask,
                    saturate=True,
                )
                c = reg.vcast(
                    reg.vcast(e, dt.float32, reg_layout=reg.RegLayout.ONE),
                    dt.float8_e4m3fn,
                    reg_layout=reg.RegLayout.TWO,
                    mask=mask,
                    saturate=True,
                )
                e4 = reg.vcast(
                    reg.vcast(o, dt.float32, reg_layout=reg.RegLayout.ONE),
                    dt.float8_e4m3fn,
                    reg_layout=reg.RegLayout.THREE,
                    mask=mask,
                    saturate=True,
                )
                ab = reg.vbitwise_or(reg.vreinterpret(a, dt.uint8), reg.vreinterpret(b, dt.uint8), mask=u8)
                cd = reg.vbitwise_or(reg.vreinterpret(c, dt.uint8), reg.vreinterpret(e4, dt.uint8), mask=u8)
                reg.vstore(out, chunk * 256, reg.vbitwise_or(ab, cd, mask=u8), u8)
            reg.vmem_bar(mode="vst_vld")
        vec_pipe_barrier(PIPE.ALL)
        mem_copy(quant[row, :], out.view(dtype=dt.float8_e4m3fn))
        mem_copy(scales[row, :], sf[:40])
        if d.const_expr(emit_bf16):
            mem_copy(normalized[row, :], yn)
        vec_pipe_barrier(PIPE.MTE3)
        set_ctrl(saved)

    @host
    def launch(x: Tensor, gamma: Tensor, quant: Tensor, scales: Tensor, normalized: Tensor = None):
        qnorm[6](x, gamma, quant, scales, normalized)

    sp = d.TensorSpec
    return d.compile(
        launch,
        sp((6, 1280), dt.bfloat16, stride=(1792, 1)),
        sp((1280,), dt.bfloat16),
        sp((6, 1280), dt.float8_e4m3fn),
        sp((6, 40), dt.uint8),
        sp((6, 1280), dt.bfloat16) if emit_bf16 else None,
    )


def run_qnorm_mx6(
    q_a: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    with_out_bf16: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Normalize BF16 [6, 1280] Q-A with row stride 1792 and pack 32-wide scales."""
    if (
        q_a.shape != (6, 1280)
        or q_a.dtype != torch.bfloat16
        or q_a.stride() != (1792, 1)
        or weight.shape != (1280,)
        or weight.dtype != torch.bfloat16
        or not weight.is_contiguous()
        or weight.device != q_a.device
    ):
        raise ValueError("Q-A norm requires BF16 [6, 1280] with row stride 1792 and a matching gamma")
    quantized = q_a.new_empty((6, 1280), dtype=torch.float8_e4m3fn)
    scale = q_a.new_empty((6, 40), dtype=torch.uint8)
    normalized = q_a.new_empty((6, 1280)) if with_out_bf16 else None
    launch = _compile_qnorm_mx6(eps, with_out_bf16)
    if with_out_bf16:
        launch(q_a, weight, quantized, scale, normalized)
    else:
        launch(q_a, weight, quantized, scale)
    return quantized, scale.view(6, 20, 2), normalized
