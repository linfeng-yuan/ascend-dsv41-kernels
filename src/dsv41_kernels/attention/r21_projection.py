"""Fused QKV/SWA + native MLA for T=6 reuse/SWA and T=5 DSpark SWA.

Use a single launch and the existing native MLA implementation. Q and the
SWA slots must be globally visible before MLA. Keep the padded scale inside
the projection, eliding only the compact scale needed by index sources.
"""

from functools import cache

import cannbotdsl as d
from cannbotdsl import (
    PIPE,
    Buffer,
    Constexpr,
    Dim,
    MemLoc,
    Tensor,
    TensorSpec,
    copy_options,
    get_block_idx,
    get_ctrl,
    get_subblock_id,
    is_aic,
    is_aiv,
    mem_copy,
    scalar,
    set_ctrl,
)
from cannbotdsl import (
    dtypes as dt,
)
from cannbotdsl.lang import vf
from cannbotdsl.lang.jit import jit
from cannbotdsl.ops import reg
from cannbotdsl.ops.matmul import matmul
from cannbotdsl.ops.reg.cast import RoundingMode
from cannbotdsl.ops.sync import (
    cube_sync_all,
    cube_sync_block_arrive,
    cube_sync_block_wait,
    onchip_rewind,
    vec_sync_all,
    vec_sync_block_arrive,
    vec_sync_block_wait,
    vec_sync_pipe,
)
from cannbotdsl.ring_buffer import RingBuffer
from cannbotdsl.tensor import from_tensor, make_layout, tile_slice

from .._internal.core_grid import TRACK_F_GRID, TRACK_OWNERS, CoreGrid
from .._internal.sync_contract import FRONT_MLA_ARRIVE, FRONT_Q_NORM, FRONT_QKV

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


@jit
def _project(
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
    preloaded_qkv_chunks: Constexpr[int] = 0,
    resident_aic: Constexpr[int] = TRACK_OWNERS,
):
    rows = x_fp8.shape[0]
    x_sf_stride = x_sf.shape[0] // 160
    emit_bf16 = False

    core = dt.int64(get_block_idx())
    sub = get_subblock_id()

    if is_aic():
        # Packed QKV uses 16 column groups, each owned by two ordered K splits.
        for owner in d.range(core, TRACK_OWNERS, resident_aic):
            nt = owner // 2
            sp = owner % 2
            if d.const_expr(preloaded_qkv_chunks > 0):
                b1_pre = Buffer(MemLoc.L1, dt.float8_e4m3fn, make_layout((preloaded_qkv_chunks, 112, 512)))
                sb1 = Buffer(MemLoc.L1, dt.float8_e8m0, make_layout((80, 112)))
                a1 = Buffer(MemLoc.L1, dt.float8_e4m3fn, make_layout((16, 2560)))
                sa1 = Buffer(MemLoc.L1, dt.float8_e8m0, make_layout((80, 16))).permute(1, 0)
                aa1 = RingBuffer(MemLoc.L0A, dt.float8_e4m3fn, make_layout((16, 256)), depth=2)
                bb1 = RingBuffer(MemLoc.L0B, dt.float8_e4m3fn, make_layout((112, 256)), depth=2)
                acc1 = Buffer(MemLoc.L0C, dt.float32, make_layout((16, 112)))
                # The prefetch belongs to the first owner. Refill the same
                # L1 allocation after it drains for an additional K split.
                if d.const_expr(resident_aic < TRACK_OWNERS):
                    if owner >= resident_aic:
                        mem_copy(
                            sb1.permute(1, 0),
                            from_tensor(
                                ws_qkv_32.view(dtype=dt.float8_e8m0),
                                dt.float8_e8m0,
                                make_layout((112, 80)),
                                offset=owner * 112 * 80,
                                data_format="nd",
                            ),
                            options=copy_options(l2_cache_ctl=4),
                        )
                        for refill in d.range(preloaded_qkv_chunks, unroll=preloaded_qkv_chunks):
                            mem_copy(
                                from_tensor(
                                    b1_pre,
                                    dt.uint8,
                                    make_layout((112 * 512,)),
                                    offset=refill * 112 * 512,
                                    data_format="nd",
                                ),
                                from_tensor(
                                    w_qkv_nz,
                                    dt.uint8,
                                    make_layout((112 * 512,)),
                                    offset=(owner * 5 + refill) * 112 * 512,
                                    data_format="nd",
                                ),
                                options=copy_options(l2_cache_ctl=4),
                            )
                if d.const_expr(preloaded_qkv_chunks < 5):
                    b1_tail = RingBuffer(
                        MemLoc.L1, dt.float8_e4m3fn, make_layout((112, 512)), depth=5 - preloaded_qkv_chunks
                    )
                    for kc_t in d.range(preloaded_qkv_chunks, 5, unroll=5 - preloaded_qkv_chunks):
                        src_t = from_tensor(
                            w_qkv_nz, dt.uint8, make_layout((112 * 512,)), offset=(owner * 5 + kc_t) * 112 * 512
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
                                y1,
                                left,
                                right,
                                init=(step == 0),
                                mx_mode=True,
                                unit_flag=dt.int32(3 if step == 9 else 2),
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
                        offset=owner * 112 * 80,
                        data_format="nd",
                    ),
                    options=copy_options(l2_cache_ctl=4),
                )
                y1 = from_tensor(acc1, dt.float32, make_layout((16, 112)))
                for kc in d.range(5, unroll=5):
                    src_1d = from_tensor(
                        w_qkv_nz, dt.uint8, make_layout((112 * 512,)), offset=(owner * 5 + kc) * 112 * 512
                    )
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
            cube_sync_all()
    cube_sync_block_arrive(PIPE.FIXPIPE, FRONT_QKV, mode=0)
    cube_sync_block_wait(PIPE.FIXPIPE, FRONT_QKV, mode=0)
    cube_sync_block_arrive(PIPE.FIXPIPE, FRONT_QKV, mode=2)
    cube_sync_all()
    onchip_rewind()

    bridge2 = RingBuffer(MemLoc.UB, dt.bfloat16, make_layout((16, 128)), depth=1)

    if is_aic():
        a2 = Buffer(MemLoc.L1, dt.float8_e4m3fn, make_layout((16, Q_A_WIDTH)))
        sa2 = Buffer(MemLoc.L1, dt.float8_e8m0, make_layout((40, 16))).permute(1, 0)
        b2 = Buffer(MemLoc.L1, dt.float8_e4m3fn, make_layout((128, Q_A_WIDTH)))
        sb2 = Buffer(MemLoc.L1, dt.float8_e8m0, make_layout((40, 128)))
        aa2 = RingBuffer(MemLoc.L0A, dt.float8_e4m3fn, make_layout((16, 256)), depth=2)
        bb2 = RingBuffer(MemLoc.L0B, dt.float8_e4m3fn, make_layout((128, 256)), depth=2)
        acc2 = Buffer(MemLoc.L0C, dt.float32, make_layout((16, 128)))

        cube_sync_block_wait(PIPE.S, FRONT_Q_NORM, mode=2)
        for owner in d.range(core, TRACK_OWNERS, resident_aic):
            src_qb = from_tensor(w_qb_nz, dt.uint8, make_layout((128 * Q_A_WIDTH,)), offset=owner * 128 * Q_A_WIDTH)
            mem_copy(
                from_tensor(b2, dt.uint8, make_layout((128 * Q_A_WIDTH,)), data_format="nd"),
                src_qb,
                options=copy_options(l2_cache_ctl=4),
            )
            mem_copy(
                sb2.permute(1, 0),
                tile_slice(ws_qb.view(dtype=dt.float8_e8m0), (128, 40), (owner, 0)),
                options=copy_options(l2_cache_ctl=4),
            )

            mem_copy(a2[:rows, None], q_quant)
            mem_copy(
                sa2[:rows, None],
                from_tensor(q_scale_pad, dt.float8_e8m0, make_layout((rows, 40), stride=(64, 1)), data_format="nd"),
            )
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
            mem_copy(bridge2.next_write(), y2, options=copy_options(unit_flag=3))
            cube_sync_all()

    if is_aiv():
        saved_ctrl = get_ctrl()
        set_ctrl(saved_ctrl & ~((1 << 60) | (1 << 48)))

        c_ub = Buffer(MemLoc.UB, dt.float32, make_layout((rows * 64,)))
        s_ub = Buffer(MemLoc.UB, dt.float32, make_layout((rows * 64,)))
        if sub == 0 and core % 4 == 3 and core < TRACK_OWNERS:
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
        vec_sync_all()

        vec_sync_block_wait(PIPE.S, FRONT_QKV, mode=2)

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
            vec_sync_all()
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
                    if d.const_expr(rows == 5):
                        biased = reg.vshr(peak, 7, mask=m16)
                    else:
                        biased = reg.vshr(reg.vadd(peak, carry, mask=m16), 7, mask=m16)
                    exp_ceil = reg.vsub(biased, bias, mask=m16)
                    rev = reg.vshl(reg.vsub(c254, exp_ceil, mask=m16), 7, mask=m16)
                    reg.vstore(q_rec, chunk * 16, rev, vl8u)
                    reg.vstore_pack(q_sc256, chunk * 32, exp_ceil, vl8u, pack_mode=reg.PackMode.B16_TO_B8)
                reg.vmem_bar(mode="vst_vld")
                raw_sc = reg.vload(q_sc256, 0)
                idx8 = reg.varange(dt.uint8(0), dt.uint8)
                g8 = reg.vbitwise_or(
                    reg.vshl(reg.vbitwise_and(idx8, reg.vdups(0x38, dt.uint8, mask=m8), mask=m8), 2, mask=m8),
                    reg.vbitwise_and(idx8, reg.vdups(7, dt.uint8, mask=m8), mask=m8),
                    mask=m8,
                )
                reg.vstore(q_sc, 0, reg.vgather_reg(raw_sc, g8), m8)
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
                    ab = reg.vbitwise_or(reg.vreinterpret(qa, dt.uint8), reg.vreinterpret(qb, dt.uint8), mask=m8)
                    cd = reg.vbitwise_or(reg.vreinterpret(qc, dt.uint8), reg.vreinterpret(qd, dt.uint8), mask=m8)
                    reg.vstore(q_o, chunk * 256, reg.vbitwise_or(ab, cd, mask=m8), m8)
            vec_sync_all()
            mem_copy(
                q_quant[core : core + 1, 0:Q_A_WIDTH].reshape(Q_A_WIDTH),
                from_tensor(q_o, dt.float8_e4m3fn, make_layout((Q_A_WIDTH,))),
            )
            mem_copy(q_scale_pad[core : core + 1, 0:64].reshape(64), q_sc[:64])
            if d.const_expr(emit_bf16):
                mem_copy(q_norm[core : core + 1, 0:Q_A_WIDTH].reshape(Q_A_WIDTH), q_x)

        vec_sync_all()
        vec_sync_block_arrive(PIPE.MTE3, FRONT_Q_NORM, mode=0)
        vec_sync_block_wait(PIPE.MTE3, FRONT_Q_NORM, mode=0)
        vec_sync_block_arrive(PIPE.MTE3, FRONT_Q_NORM, mode=2)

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
                vec_sync_all()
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
                    mean_sq = reg.vadds(reg.vmuls(sq_sum, dt.float32(1.0 / SWA_KV_WIDTH), mask=fm32), kv_eps, mask=fm32)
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
                        ab = reg.vbitwise_or(reg.vreinterpret(qa, dt.uint8), reg.vreinterpret(qb, dt.uint8), mask=m8)
                        cd = reg.vbitwise_or(reg.vreinterpret(qc, dt.uint8), reg.vreinterpret(qd, dt.uint8), mask=m8)
                        reg.vstore(kv_out, chunk * 256, reg.vbitwise_or(ab, cd, mask=m8), m8)
                    scales, _ = reg.vload_deinterleave(kv_sc, 0)
                    sc_out = from_tensor(kv_out, dt.uint16, make_layout((288,)))
                    reg.vstore(sc_out, 256, scales, vl16u)
                    reg.vmem_bar(mode="vst_vld")
                vec_sync_all()
                start = slot * SWA_ROW_UNITS + (slot // SWA_BLOCK_TOKENS) * gap_u32
                mem_copy(cache[start : start + SWA_ROW_UNITS, 0:32].reshape(SWA_ROW_BYTES), kv_out[:SWA_ROW_BYTES])
                vec_sync_pipe(PIPE.MTE3)

        for owner in d.range(core, TRACK_OWNERS, resident_aic):
            t2 = bridge2.next_read()
            if sub == 0:
                if owner % 4 == 3:
                    with vf(mode="simd"):
                        full = reg.full_mask()
                        m16 = reg.create_mask("all", elem_bits=16)
                        for t in d.range(rows, unroll=rows):
                            idx = t * 128 + 64
                            pair = reg.vload(t2, idx)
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
                                t2,
                                idx,
                                reg.vcast(merged, dt.bfloat16, mask=full, rounding=RoundingMode.RN),
                                full,
                                pack_mode=reg.PackMode.B32_TO_B16,
                            )
                        reg.vmem_bar(mode="vst_vld")
                    vec_sync_all()
                mem_copy(q_out[0:rows, owner * 128 : (owner + 1) * 128], t2[:rows, None])
                vec_sync_pipe(PIPE.MTE3)
        set_ctrl(saved_ctrl)


@cache
def build_r21_projection_stage(
    rows: int,
    projection_stride: int,
    has_cmp: bool,
    *,
    preloaded_qkv: bool = False,
    preloaded_qkv_chunks: int = 0,
    grid: CoreGrid = TRACK_F_GRID,
):
    """Return R21 QKV, RoPE and SWA write followed by the MLA tail event."""
    if rows not in (5, 6) or projection_stride not in (rows, 32) or (rows == 5 and has_cmp):
        raise ValueError("Unsupported R21 projection geometry")
    resident_aic = grid.num_aic
    chunks = preloaded_qkv_chunks if preloaded_qkv_chunks > 0 else (5 if preloaded_qkv else 0)

    @jit
    def project(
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
        gap: dt.int64,
        q_eps: dt.float32,
        kv_eps: dt.float32,
    ):
        _project(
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
            gap,
            q_eps,
            kv_eps,
            preloaded_qkv_chunks=chunks,
            resident_aic=resident_aic,
        )
        cube_sync_all()
        vec_sync_all()
        if is_aiv():
            vec_sync_block_arrive(PIPE.MTE3, FRONT_MLA_ARRIVE, mode=0)

    return project


def r21_projection_tensor_specs(projection_rows: int, sf_stride: int) -> tuple:
    """Return the stable 21-argument R21 tensor and scalar signature."""
    u_dim = Dim("units", min=17, max=1 << 33)
    return (
        TensorSpec((projection_rows, H_DIM), dt.float8_e4m3fn),
        TensorSpec((80 * sf_stride * 2,), dt.uint8),
        TensorSpec((QKV_WIDTH * H_DIM,), dt.uint8),
        TensorSpec((32, 112, 80), dt.uint8),
        TensorSpec((Q_A_WIDTH,), dt.bfloat16),
        TensorSpec((SWA_KV_WIDTH,), dt.bfloat16),
        TensorSpec((Q_OUT_WIDTH * Q_A_WIDTH,), dt.uint8),
        TensorSpec((Q_OUT_WIDTH, Q_A_WIDTH // 32), dt.uint8),
        TensorSpec((projection_rows, 64), dt.float32),
        TensorSpec((projection_rows, 64), dt.float32),
        TensorSpec((projection_rows,), dt.int64),
        TensorSpec((u_dim, 32), dt.uint8),
        TensorSpec((2, projection_rows, QKV_WIDTH), dt.float32),
        TensorSpec((projection_rows, 64), dt.uint8),
        TensorSpec((projection_rows, Q_A_WIDTH), dt.float8_e4m3fn),
        TensorSpec((projection_rows, Q_A_WIDTH // 32), dt.uint8),
        TensorSpec((projection_rows, Q_A_WIDTH), dt.bfloat16),
        TensorSpec((projection_rows, Q_OUT_WIDTH), dt.bfloat16),
        dt.int64,
        dt.float32,
        dt.float32,
    )
