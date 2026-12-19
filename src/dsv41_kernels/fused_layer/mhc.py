# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Pure-AIV 43-core single-barrier zero-bypass MegaMHC + RMSNorm + MXFP8 kernel.

Optimized for DeepSeek-V4.1 TP8 decode (T=6, H=5120, hc_mult=4, sinkhorn_iters=20)
on Ascend 950DT using CANNbotDSL 0.8.4.
"""

from functools import cache
from typing import Any

import torch

from .._internal.sync_contract import STANDALONE_MHC_REDUCE_READY

T_FIXED = 6
R_FIXED = 4
H_FIXED = 5120
K_FIXED = R_FIXED * H_FIXED  # 20480
OUT_C = R_FIXED * (R_FIXED + 2)  # 24
ITERS_FIXED = 20

NUM_WORKERS = 40
W_COLS = H_FIXED // NUM_WORKERS  # 128 = 2 x 64 lanes
NUM_SINK = 3
NUM_BLOCKS = NUM_WORKERS + NUM_SINK  # 43 <= 64
PART_STRIDE = 32
RMS_OFF_FLOATS = T_FIXED * NUM_WORKERS * PART_STRIDE  # 7680
HIN_OFF_FLOATS = RMS_OFF_FLOATS + NUM_WORKERS * 8 + 64  # 8064
SCRATCH_FLOATS = HIN_OFF_FLOATS + T_FIXED * H_FIXED  # 38784 (~155 KB)

P2_CHUNKS = 5
P2_W = H_FIXED // P2_CHUNKS  # 1024 -> 32 MX32 groups = 32B routed_sf
P2_AIVS = T_FIXED * P2_CHUNKS  # 30
# DeepGEMM accepts an int16 MN-major scale without repacking only
# when stride(-1) equals M. Keep padding local to the vector stores.
GEMM_SF_COL_STRIDE = T_FIXED
GEMM_SF_UB_STRIDE = 32
GEMM_SF_COLS = H_FIXED // 64  # 80
GEMM_SF_MIN_BYTES = GEMM_SF_COLS * GEMM_SF_COL_STRIDE * 2

CACHE_BYPASS = 4
FP4_CTRL_CLEAR_MASK = (1 << 60) | (1 << 48)


@cache
def compile_mhc(quant_mode: int) -> Any:
    import cannbotdsl as d
    from cannbotdsl import (
        PIPE,
        Buffer,
        MemLoc,
        Tensor,
        copy_options,
        get_block_idx,
        get_ctrl,
        host,
        jit,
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
    from cannbotdsl.ops.sync import BlockSync, vec_pipe_barrier
    from cannbotdsl.tensor import from_tensor, make_layout

    @jit
    def _quant_dual_group(y_f32, q_fp8, sf_u8, n_vec64: d.Constexpr[int]):
        with vf(mode="simd"):
            all32 = reg.full_mask()
            first, _ = reg.update_mask(32, elem_bits=32)
            idx = reg.varange(dt.uint32(0), dt.uint32)
            high = reg.vadds(
                reg.vbitwise_and(idx, reg.vdups(dt.uint32(31), dtype=dt.uint32), mask=all32),
                dt.uint32(32),
                mask=all32,
            )
            inv448 = reg.vdups(dt.float32(1.0 / 448.0), dtype=dt.float32)
            tiny = reg.vdups(dt.float32(1.0e-38), dtype=dt.float32)
            c_ceil = reg.vdups(dt.uint32(0x007FFFFF), dtype=dt.uint32)
            c_254 = reg.vdups(dt.uint32(254), dtype=dt.uint32)
            for j in d.range(n_vec64, unroll=2):
                val = reg.vload(y_f32, j * 64)
                mag = reg.vabs(val, mask=all32)
                lo_max = reg.vdup(reg.vreduce_max(mag, mask=first), mask=all32)
                hi_max = reg.vdup(reg.vreduce_max(reg.vgather_reg(mag, high), mask=first), mask=all32)
                peak = reg.vselect(lo_max, hi_max, cond_mask=first)
                su = reg.vreinterpret(reg.vmul(reg.vmax(peak, tiny, mask=all32), inv448, mask=all32), dt.uint32)
                code = reg.vmin(reg.vshr(reg.vadd(su, c_ceil, mask=all32), 23, mask=all32), c_254, mask=all32)
                inv = reg.vshl(reg.vsub(c_254, code, mask=all32), 23, mask=all32)
                z = reg.vmul(val, reg.vreinterpret(inv, dt.float32), mask=all32)
                q = reg.vcast(z, dt.float8_e4m3fn, mask=all32, saturate=True)
                reg.vstore_pack(q_fp8, j * 64, q, all32, pack_mode=reg.PackMode.B32_TO_B8)
                reg.vstore_first(sf_u8, j * 2, reg.vreinterpret_lanes(code, dt.uint8))
                reg.vstore_first(sf_u8, j * 2 + 1, reg.vreinterpret_lanes(reg.vgather_reg(code, high), dt.uint8))
            reg.vmem_bar(mode="vst_vld")

    @kernel(schedmode=1)
    def neon_mhc_kernel(
        x_gm: Tensor,
        res_gm: Tensor,
        pre_gm: Tensor,
        post_gm: Tensor,
        comb_gm: Tensor,
        fn_gm: Tensor,
        scale_gm: Tensor,
        base_gm: Tensor,
        gamma_gm: Tensor,
        scratch_gm: Tensor,
        new_res_gm: Tensor,
        new_pre_gm: Tensor,
        new_post_gm: Tensor,
        new_comb_gm: Tensor,
        y_bf16_gm: Tensor,
        y_fp8_gm: Tensor,
        y_sf_gm: Tensor,
        norm_eps: dt.float32,
        hc_eps: dt.float32,
    ):
        aiv = dt.int64(get_block_idx())
        saved = get_ctrl()
        set_ctrl(saved & ~FP4_CTRL_CLEAR_MASK)

        h_in_ub = Buffer(MemLoc.UB, dt.float32, make_layout((T_FIXED * W_COLS,)))
        gamma_ub = Buffer(MemLoc.UB, dt.bfloat16, make_layout((W_COLS,)))
        sc_ub = Buffer(MemLoc.UB, dt.float32, make_layout((8,)))
        bs_ub = Buffer(MemLoc.UB, dt.float32, make_layout((32,)))

        if aiv < NUM_WORKERS:
            c_off = aiv * W_COLS
            res_ub = Buffer(MemLoc.UB, dt.bfloat16, make_layout((T_FIXED * R_FIXED, W_COLS)))
            x_ub = Buffer(MemLoc.UB, dt.bfloat16, make_layout((T_FIXED, W_COLS)))
            comb_ub = Buffer(MemLoc.UB, dt.float32, make_layout((T_FIXED * 16,)))
            post_ub = Buffer(MemLoc.UB, dt.float32, make_layout((32,)))
            pre_ub = Buffer(MemLoc.UB, dt.float32, make_layout((32,)))

            mem_copy(res_ub, res_gm.reshape(T_FIXED * R_FIXED, H_FIXED)[0 : T_FIXED * R_FIXED, c_off : c_off + W_COLS])
            mem_copy(x_ub, x_gm[0:T_FIXED, c_off : c_off + W_COLS])
            if d.const_expr(quant_mode != 1):
                mem_copy(gamma_ub, gamma_gm[c_off : c_off + W_COLS])
            mem_copy(comb_ub, from_tensor(comb_gm, dt.float32, make_layout((T_FIXED * 16,))))
            mem_copy(post_ub[0:24], from_tensor(post_gm, dt.float32, make_layout((24,))))
            mem_copy(pre_ub[0:24], from_tensor(pre_gm, dt.float32, make_layout((24,))))
            vec_pipe_barrier(PIPE.MTE2)

            fn_ub = Buffer(MemLoc.UB, dt.float32, make_layout((R_FIXED * OUT_C, W_COLS)))
            for r in range(R_FIXED):
                src = from_tensor(
                    fn_gm,
                    dt.float32,
                    make_layout((OUT_C, W_COLS), stride=(K_FIXED, 1)),
                    offset=(r * H_FIXED + c_off) * 4,
                )
                mem_copy(
                    fn_ub[r * OUT_C : (r + 1) * OUT_C, 0:W_COLS], src, options=copy_options(l2_cache_ctl=CACHE_BYPASS)
                )

            nr_f32 = Buffer(MemLoc.UB, dt.float32, make_layout((R_FIXED * T_FIXED * W_COLS,)))
            nr_bf = Buffer(MemLoc.UB, dt.bfloat16, make_layout((T_FIXED * R_FIXED, W_COLS)))
            part_ub = Buffer(MemLoc.UB, dt.float32, make_layout((T_FIXED * PART_STRIDE,)))
            rms_out_ub = Buffer(MemLoc.UB, dt.float32, make_layout((8,)))
            res_f = res_ub.reshape(T_FIXED * R_FIXED * W_COLS)
            x_f = x_ub.reshape(T_FIXED * W_COLS)
            nrb_f = nr_bf.reshape(T_FIXED * R_FIXED * W_COLS)

            with vf(mode="simd"):
                fm = reg.full_mask()
                z0 = reg.vdups(dt.float32(0.0), dtype=dt.float32)
                reg.vstore(rms_out_ub, 0, z0, reg.create_mask("vl8", elem_bits=32))
                for t in d.range(T_FIXED):
                    t_x = t * W_COLS
                    t_r = t * R_FIXED * W_COLS
                    x_lo = reg.vcast(
                        reg.vload_unpack(x_f, t_x + 0, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=fm
                    )
                    x_hi = reg.vcast(
                        reg.vload_unpack(x_f, t_x + 64, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=fm
                    )
                    r0_lo = reg.vcast(
                        reg.vload_unpack(res_f, t_r + 0, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=fm
                    )
                    r0_hi = reg.vcast(
                        reg.vload_unpack(res_f, t_r + 64, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=fm
                    )
                    r1_lo = reg.vcast(
                        reg.vload_unpack(res_f, t_r + W_COLS + 0, unpack_mode=reg.UnpackMode.B16_TO_B32),
                        dt.float32,
                        mask=fm,
                    )
                    r1_hi = reg.vcast(
                        reg.vload_unpack(res_f, t_r + W_COLS + 64, unpack_mode=reg.UnpackMode.B16_TO_B32),
                        dt.float32,
                        mask=fm,
                    )
                    r2_lo = reg.vcast(
                        reg.vload_unpack(res_f, t_r + 2 * W_COLS + 0, unpack_mode=reg.UnpackMode.B16_TO_B32),
                        dt.float32,
                        mask=fm,
                    )
                    r2_hi = reg.vcast(
                        reg.vload_unpack(res_f, t_r + 2 * W_COLS + 64, unpack_mode=reg.UnpackMode.B16_TO_B32),
                        dt.float32,
                        mask=fm,
                    )
                    r3_lo = reg.vcast(
                        reg.vload_unpack(res_f, t_r + 3 * W_COLS + 0, unpack_mode=reg.UnpackMode.B16_TO_B32),
                        dt.float32,
                        mask=fm,
                    )
                    r3_hi = reg.vcast(
                        reg.vload_unpack(res_f, t_r + 3 * W_COLS + 64, unpack_mode=reg.UnpackMode.B16_TO_B32),
                        dt.float32,
                        mask=fm,
                    )
                    h_lo, h_hi, ss_hc = z0, z0, z0
                    for r in d.range(R_FIXED):
                        c0 = reg.vload_broadcast(comb_ub, t * 16 + r)
                        c1 = reg.vload_broadcast(comb_ub, t * 16 + 4 + r)
                        c2 = reg.vload_broadcast(comb_ub, t * 16 + 8 + r)
                        c3 = reg.vload_broadcast(comb_ub, t * 16 + 12 + r)
                        po = reg.vload_broadcast(post_ub, t * 4 + r)
                        pr = reg.vload_broadcast(pre_ub, t * 4 + r)
                        y_lo = reg.vmula(
                            reg.vmula(
                                reg.vmula(
                                    reg.vmula(reg.vmul(x_lo, po, mask=fm), r0_lo, c0, mask=fm), r1_lo, c1, mask=fm
                                ),
                                r2_lo,
                                c2,
                                mask=fm,
                            ),
                            r3_lo,
                            c3,
                            mask=fm,
                        )
                        y_hi = reg.vmula(
                            reg.vmula(
                                reg.vmula(
                                    reg.vmula(reg.vmul(x_hi, po, mask=fm), r0_hi, c0, mask=fm), r1_hi, c1, mask=fm
                                ),
                                r2_hi,
                                c2,
                                mask=fm,
                            ),
                            r3_hi,
                            c3,
                            mask=fm,
                        )
                        reg.vstore_pack(
                            nrb_f,
                            t_r + r * W_COLS + 0,
                            reg.vcast(y_lo, dt.bfloat16, mask=fm, rounding=RoundingMode.RN),
                            fm,
                            pack_mode=reg.PackMode.B32_TO_B16,
                        )
                        reg.vstore_pack(
                            nrb_f,
                            t_r + r * W_COLS + 64,
                            reg.vcast(y_hi, dt.bfloat16, mask=fm, rounding=RoundingMode.RN),
                            fm,
                            pack_mode=reg.PackMode.B32_TO_B16,
                        )
                        nr_off = (r * T_FIXED + t) * W_COLS
                        reg.vstore(nr_f32, nr_off + 0, y_lo, fm)
                        reg.vstore(nr_f32, nr_off + 64, y_hi, fm)
                        ss_hc = reg.vmula(reg.vmula(ss_hc, y_lo, y_lo, mask=fm), y_hi, y_hi, mask=fm)
                        h_lo = reg.vmula(h_lo, y_lo, pr, mask=fm)
                        h_hi = reg.vmula(h_hi, y_hi, pr, mask=fm)
                    reg.vstore(h_in_ub, t_x + 0, h_lo, fm)
                    reg.vstore(h_in_ub, t_x + 64, h_hi, fm)
                    reg.vstore_first(part_ub, t * PART_STRIDE + OUT_C, reg.vreduce_sum(ss_hc, mask=fm))
                    reg.vstore_first(
                        rms_out_ub,
                        t,
                        reg.vreduce_sum(reg.vmula(reg.vmul(h_lo, h_lo, mask=fm), h_hi, h_hi, mask=fm), mask=fm),
                    )
                reg.vmem_bar(mode="vst_vld")

            mem_copy(
                new_res_gm.reshape(T_FIXED * R_FIXED, H_FIXED)[0 : T_FIXED * R_FIXED, c_off : c_off + W_COLS], nr_bf
            )
            mem_copy(
                from_tensor(scratch_gm, dt.float32, make_layout((8,)), offset=(RMS_OFF_FLOATS + aiv * 8) * 4),
                rms_out_ub,
            )
            if d.const_expr(quant_mode == 1):
                dst_hin = from_tensor(
                    scratch_gm,
                    dt.float32,
                    make_layout((T_FIXED, W_COLS), stride=(H_FIXED, 1)),
                    offset=(HIN_OFF_FLOATS + c_off) * 4,
                )
                mem_copy(dst_hin, h_in_ub.reshape(T_FIXED, W_COLS))

            vec_pipe_barrier(PIPE.MTE2)
            fn_f = fn_ub.reshape(R_FIXED * OUT_C * W_COLS)

            with vf(mode="simd"):
                fm = reg.full_mask()
                for o in d.range(OUT_C):
                    fo0 = o * W_COLS
                    f0_lo, f0_hi = reg.vload(fn_f, fo0), reg.vload(fn_f, fo0 + 64)
                    a0 = reg.vmula(
                        reg.vmul(reg.vload(nr_f32, 0 * W_COLS), f0_lo, mask=fm),
                        reg.vload(nr_f32, 0 * W_COLS + 64),
                        f0_hi,
                        mask=fm,
                    )
                    a1 = reg.vmula(
                        reg.vmul(reg.vload(nr_f32, 1 * W_COLS), f0_lo, mask=fm),
                        reg.vload(nr_f32, 1 * W_COLS + 64),
                        f0_hi,
                        mask=fm,
                    )
                    a2 = reg.vmula(
                        reg.vmul(reg.vload(nr_f32, 2 * W_COLS), f0_lo, mask=fm),
                        reg.vload(nr_f32, 2 * W_COLS + 64),
                        f0_hi,
                        mask=fm,
                    )
                    a3 = reg.vmula(
                        reg.vmul(reg.vload(nr_f32, 3 * W_COLS), f0_lo, mask=fm),
                        reg.vload(nr_f32, 3 * W_COLS + 64),
                        f0_hi,
                        mask=fm,
                    )
                    a4 = reg.vmula(
                        reg.vmul(reg.vload(nr_f32, 4 * W_COLS), f0_lo, mask=fm),
                        reg.vload(nr_f32, 4 * W_COLS + 64),
                        f0_hi,
                        mask=fm,
                    )
                    a5 = reg.vmula(
                        reg.vmul(reg.vload(nr_f32, 5 * W_COLS), f0_lo, mask=fm),
                        reg.vload(nr_f32, 5 * W_COLS + 64),
                        f0_hi,
                        mask=fm,
                    )
                    for r in d.range(1, R_FIXED):
                        fo = (r * OUT_C + o) * W_COLS
                        f_lo, f_hi = reg.vload(fn_f, fo), reg.vload(fn_f, fo + 64)
                        rb = r * T_FIXED * W_COLS
                        a0 = reg.vmula(
                            reg.vmula(a0, reg.vload(nr_f32, rb + 0 * W_COLS), f_lo, mask=fm),
                            reg.vload(nr_f32, rb + 0 * W_COLS + 64),
                            f_hi,
                            mask=fm,
                        )
                        a1 = reg.vmula(
                            reg.vmula(a1, reg.vload(nr_f32, rb + 1 * W_COLS), f_lo, mask=fm),
                            reg.vload(nr_f32, rb + 1 * W_COLS + 64),
                            f_hi,
                            mask=fm,
                        )
                        a2 = reg.vmula(
                            reg.vmula(a2, reg.vload(nr_f32, rb + 2 * W_COLS), f_lo, mask=fm),
                            reg.vload(nr_f32, rb + 2 * W_COLS + 64),
                            f_hi,
                            mask=fm,
                        )
                        a3 = reg.vmula(
                            reg.vmula(a3, reg.vload(nr_f32, rb + 3 * W_COLS), f_lo, mask=fm),
                            reg.vload(nr_f32, rb + 3 * W_COLS + 64),
                            f_hi,
                            mask=fm,
                        )
                        a4 = reg.vmula(
                            reg.vmula(a4, reg.vload(nr_f32, rb + 4 * W_COLS), f_lo, mask=fm),
                            reg.vload(nr_f32, rb + 4 * W_COLS + 64),
                            f_hi,
                            mask=fm,
                        )
                        a5 = reg.vmula(
                            reg.vmula(a5, reg.vload(nr_f32, rb + 5 * W_COLS), f_lo, mask=fm),
                            reg.vload(nr_f32, rb + 5 * W_COLS + 64),
                            f_hi,
                            mask=fm,
                        )
                    reg.vstore_first(part_ub, 0 * PART_STRIDE + o, reg.vreduce_sum(a0, mask=fm))
                    reg.vstore_first(part_ub, 1 * PART_STRIDE + o, reg.vreduce_sum(a1, mask=fm))
                    reg.vstore_first(part_ub, 2 * PART_STRIDE + o, reg.vreduce_sum(a2, mask=fm))
                    reg.vstore_first(part_ub, 3 * PART_STRIDE + o, reg.vreduce_sum(a3, mask=fm))
                    reg.vstore_first(part_ub, 4 * PART_STRIDE + o, reg.vreduce_sum(a4, mask=fm))
                    reg.vstore_first(part_ub, 5 * PART_STRIDE + o, reg.vreduce_sum(a5, mask=fm))
                reg.vmem_bar(mode="vst_vld")

            dst_hc = from_tensor(
                scratch_gm,
                dt.float32,
                make_layout((T_FIXED, PART_STRIDE), stride=(NUM_WORKERS * PART_STRIDE, 1)),
                offset=aiv * PART_STRIDE * 4,
            )
            mem_copy(dst_hc, part_ub.reshape(T_FIXED, PART_STRIDE))
            vec_pipe_barrier(PIPE.MTE3)
        else:
            mem_copy(sc_ub[0:3], scale_gm[0:3])
            mem_copy(bs_ub[0:OUT_C], base_gm[0:OUT_C])
            vec_pipe_barrier(PIPE.MTE2)

        sync0 = BlockSync("all_vec_to_vec", flag_id=STANDALONE_MHC_REDUCE_READY)
        sync0.arrive(PIPE.MTE3)
        sync0.wait(PIPE.MTE2)

        if aiv < NUM_WORKERS:
            c_off = aiv * W_COLS
            if d.const_expr(quant_mode != 1):
                rms_all = Buffer(MemLoc.UB, dt.float32, make_layout((NUM_WORKERS * 8,)))
                mem_copy(
                    rms_all,
                    from_tensor(scratch_gm, dt.float32, make_layout((NUM_WORKERS * 8,)), offset=RMS_OFF_FLOATS * 4),
                )
                vec_pipe_barrier(PIPE.MTE2)

                y_bf_ub = Buffer(MemLoc.UB, dt.bfloat16, make_layout((T_FIXED, W_COLS)))
                y_f32_ub = Buffer(MemLoc.UB, dt.float32, make_layout((T_FIXED * W_COLS,)))
                inv_rms_ub = Buffer(MemLoc.UB, dt.float32, make_layout((8,)))
                ybf_f = y_bf_ub.reshape(T_FIXED * W_COLS)

                with vf(mode="simd"):
                    fm = reg.full_mask()
                    vl32 = reg.create_mask("vl32", elem_bits=32)
                    vl16 = reg.create_mask("vl16", elem_bits=32)
                    vl8 = reg.create_mask("vl8", elem_bits=32)
                    iot = reg.varange(dt.uint32(0), dt.uint32)
                    acc64 = reg.vadd(
                        reg.vadd(
                            reg.vadd(reg.vload(rms_all, 0), reg.vload(rms_all, 64), mask=fm),
                            reg.vadd(reg.vload(rms_all, 128), reg.vload(rms_all, 192), mask=fm),
                            mask=fm,
                        ),
                        reg.vload(rms_all, 256),
                        mask=fm,
                    )
                    v32 = reg.vadd(acc64, reg.vgather_reg(acc64, reg.vadds(iot, dt.uint32(32), mask=vl32)), mask=vl32)
                    v16 = reg.vadd(v32, reg.vgather_reg(v32, reg.vadds(iot, dt.uint32(16), mask=vl16)), mask=vl16)
                    v8 = reg.vadd(v16, reg.vgather_reg(v16, reg.vadds(iot, dt.uint32(8), mask=vl8)), mask=vl8)
                    inv_v8 = reg.vdiv(
                        reg.vdups(dt.float32(1.0), dtype=dt.float32),
                        reg.vsqrt(
                            reg.vadds(reg.vmuls(v8, dt.float32(1.0 / H_FIXED), mask=vl8), norm_eps, mask=vl8), mask=vl8
                        ),
                        mask=vl8,
                    )
                    reg.vstore(inv_rms_ub, 0, inv_v8, vl8)
                    reg.vmem_bar(mode="vst_vld")

                    g_lo = reg.vcast(
                        reg.vload_unpack(gamma_ub, 0, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=fm
                    )
                    g_hi = reg.vcast(
                        reg.vload_unpack(gamma_ub, 64, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=fm
                    )
                    for t in d.range(T_FIXED):
                        ir = reg.vload_broadcast(inv_rms_ub, t)
                        h_lo = reg.vmul(reg.vmul(reg.vload(h_in_ub, t * W_COLS + 0), ir, mask=fm), g_lo, mask=fm)
                        h_hi = reg.vmul(reg.vmul(reg.vload(h_in_ub, t * W_COLS + 64), ir, mask=fm), g_hi, mask=fm)
                        bf_lo = reg.vcast(h_lo, dt.bfloat16, mask=fm, rounding=RoundingMode.RN)
                        bf_hi = reg.vcast(h_hi, dt.bfloat16, mask=fm, rounding=RoundingMode.RN)
                        reg.vstore_pack(ybf_f, t * W_COLS + 0, bf_lo, fm, pack_mode=reg.PackMode.B32_TO_B16)
                        reg.vstore_pack(ybf_f, t * W_COLS + 64, bf_hi, fm, pack_mode=reg.PackMode.B32_TO_B16)
                        if d.const_expr(quant_mode == 2):
                            reg.vstore(y_f32_ub, t * W_COLS + 0, reg.vcast(bf_lo, dt.float32, mask=fm), fm)
                            reg.vstore(y_f32_ub, t * W_COLS + 64, reg.vcast(bf_hi, dt.float32, mask=fm), fm)
                    reg.vmem_bar(mode="vst_vld")

                mem_copy(y_bf16_gm[0:T_FIXED, c_off : c_off + W_COLS], y_bf_ub)

                if d.const_expr(quant_mode == 2):
                    q_ub = Buffer(MemLoc.UB, dt.float8_e4m3fn, make_layout((T_FIXED, W_COLS)))
                    sf_ub = Buffer(MemLoc.UB, dt.uint8, make_layout((32,)))
                    gsf_out = Buffer(MemLoc.UB, dt.int16, make_layout((2, GEMM_SF_UB_STRIDE)))
                    _quant_dual_group(y_f32_ub, q_ub.reshape(T_FIXED * W_COLS), sf_ub, 12)
                    mem_copy(y_fp8_gm[0:T_FIXED, c_off : c_off + W_COLS], q_ub)
                    sf_u32 = from_tensor(sf_ub, dt.uint32, make_layout((8,)))
                    with vf(mode="simd"):
                        vl8 = reg.create_mask("vl8", elem_bits=32)
                        v_all = reg.vload(sf_u32, 0)
                        c0_u32 = reg.vbitwise_and(v_all, reg.vdups(dt.uint32(0xFFFF), dtype=dt.uint32), mask=vl8)
                        c1_u32 = reg.vshr(v_all, 16, mask=vl8)
                        reg.vstore_pack(
                            gsf_out.reshape(64),
                            0,
                            reg.vreinterpret_lanes(c0_u32, dt.int16),
                            vl8,
                            pack_mode=reg.PackMode.B32_TO_B16,
                        )
                        reg.vstore_pack(
                            gsf_out.reshape(64),
                            GEMM_SF_UB_STRIDE,
                            reg.vreinterpret_lanes(c1_u32, dt.int16),
                            vl8,
                            pack_mode=reg.PackMode.B32_TO_B16,
                        )
                        reg.vmem_bar(mode="vst_vld")
                    # Each worker owns two columns. Only six rows are
                    # live, so the 40 disjoint stores cover exactly 960 bytes.
                    target = from_tensor(y_sf_gm, dt.int16, make_layout((2, T_FIXED)), offset=aiv * 2 * T_FIXED * 2)
                    mem_copy(target, gsf_out[None, :T_FIXED])
            else:
                if aiv < P2_AIVS:
                    tok2 = aiv // P2_CHUNKS
                    chk2 = aiv - tok2 * P2_CHUNKS
                    c2_off = chk2 * P2_W

                    rms_all = Buffer(MemLoc.UB, dt.float32, make_layout((NUM_WORKERS * 8,)))
                    h_row = Buffer(MemLoc.UB, dt.float32, make_layout((P2_W,)))
                    g_row = Buffer(MemLoc.UB, dt.bfloat16, make_layout((P2_W,)))
                    mem_copy(
                        rms_all,
                        from_tensor(scratch_gm, dt.float32, make_layout((NUM_WORKERS * 8,)), offset=RMS_OFF_FLOATS * 4),
                    )
                    mem_copy(
                        h_row,
                        from_tensor(
                            scratch_gm,
                            dt.float32,
                            make_layout((P2_W,)),
                            offset=(HIN_OFF_FLOATS + tok2 * H_FIXED + c2_off) * 4,
                        ),
                    )
                    mem_copy(g_row, gamma_gm[c2_off : c2_off + P2_W])
                    vec_pipe_barrier(PIPE.MTE2)

                    y_bf_row = Buffer(MemLoc.UB, dt.bfloat16, make_layout((P2_W,)))
                    y_f32_row = Buffer(MemLoc.UB, dt.float32, make_layout((P2_W,)))
                    inv_rms_ub = Buffer(MemLoc.UB, dt.float32, make_layout((8,)))

                    with vf(mode="simd"):
                        fm = reg.full_mask()
                        vl32 = reg.create_mask("vl32", elem_bits=32)
                        vl16 = reg.create_mask("vl16", elem_bits=32)
                        vl8 = reg.create_mask("vl8", elem_bits=32)
                        iot = reg.varange(dt.uint32(0), dt.uint32)
                        acc64 = reg.vadd(
                            reg.vadd(
                                reg.vadd(reg.vload(rms_all, 0), reg.vload(rms_all, 64), mask=fm),
                                reg.vadd(reg.vload(rms_all, 128), reg.vload(rms_all, 192), mask=fm),
                                mask=fm,
                            ),
                            reg.vload(rms_all, 256),
                            mask=fm,
                        )
                        v32 = reg.vadd(
                            acc64, reg.vgather_reg(acc64, reg.vadds(iot, dt.uint32(32), mask=vl32)), mask=vl32
                        )
                        v16 = reg.vadd(v32, reg.vgather_reg(v32, reg.vadds(iot, dt.uint32(16), mask=vl16)), mask=vl16)
                        v8 = reg.vadd(v16, reg.vgather_reg(v16, reg.vadds(iot, dt.uint32(8), mask=vl8)), mask=vl8)
                        inv_v8 = reg.vdiv(
                            reg.vdups(dt.float32(1.0), dtype=dt.float32),
                            reg.vsqrt(
                                reg.vadds(reg.vmuls(v8, dt.float32(1.0 / H_FIXED), mask=vl8), norm_eps, mask=vl8),
                                mask=vl8,
                            ),
                            mask=vl8,
                        )
                        reg.vstore(inv_rms_ub, 0, inv_v8, vl8)
                        reg.vmem_bar(mode="vst_vld")

                        ir = reg.vload_broadcast(inv_rms_ub, tok2)
                        for v in d.range(16, unroll=2):
                            off = v * 64
                            gv = reg.vcast(
                                reg.vload_unpack(g_row, off, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=fm
                            )
                            hv = reg.vmul(reg.vmul(reg.vload(h_row, off), ir, mask=fm), gv, mask=fm)
                            bfv = reg.vcast(hv, dt.bfloat16, mask=fm, rounding=RoundingMode.RN)
                            reg.vstore_pack(y_bf_row, off, bfv, fm, pack_mode=reg.PackMode.B32_TO_B16)
                            reg.vstore(y_f32_row, off, reg.vcast(bfv, dt.float32, mask=fm), fm)
                        reg.vmem_bar(mode="vst_vld")

                    mem_copy(y_bf16_gm[tok2 : tok2 + 1, c2_off : c2_off + P2_W].reshape(P2_W), y_bf_row)
                    q_row = Buffer(MemLoc.UB, dt.float8_e4m3fn, make_layout((P2_W,)))
                    sf_row = Buffer(MemLoc.UB, dt.uint8, make_layout((32,)))
                    _quant_dual_group(y_f32_row, q_row, sf_row, 16)
                    mem_copy(y_fp8_gm[tok2 : tok2 + 1, c2_off : c2_off + P2_W].reshape(P2_W), q_row)
                    mem_copy(
                        from_tensor(y_sf_gm, dt.uint8, make_layout((32,)), offset=tok2 * (H_FIXED // 32) + chk2 * 32),
                        sf_row,
                    )

            vec_pipe_barrier(PIPE.MTE3)
        else:
            pair_id = aiv - NUM_WORKERS
            tok0 = pair_id * 2
            p_pair = Buffer(MemLoc.UB, dt.float32, make_layout((2 * NUM_WORKERS * PART_STRIDE,)))
            mem_copy(
                p_pair,
                from_tensor(
                    scratch_gm,
                    dt.float32,
                    make_layout((2 * NUM_WORKERS * PART_STRIDE,)),
                    offset=tok0 * NUM_WORKERS * PART_STRIDE * 4,
                ),
            )
            vec_pipe_barrier(PIPE.MTE2)

            out_pre = Buffer(MemLoc.UB, dt.float32, make_layout((8,)))
            out_post = Buffer(MemLoc.UB, dt.float32, make_layout((8,)))
            out_comb = Buffer(MemLoc.UB, dt.float32, make_layout((32,)))

            with vf(mode="simd"):
                fm = reg.full_mask()
                vl32 = reg.create_mask("vl32", elem_bits=32)
                vl8 = reg.create_mask("vl8", elem_bits=32)
                iot = reg.varange(dt.uint32(0), dt.uint32)
                s0 = reg.vload(p_pair, 0)
                s1 = reg.vload(p_pair, NUM_WORKERS * PART_STRIDE)
                for kk in d.range(1, 20, unroll=4):
                    s0 = reg.vadd(s0, reg.vload(p_pair, kk * 64), mask=fm)
                    s1 = reg.vadd(s1, reg.vload(p_pair, NUM_WORKERS * PART_STRIDE + kk * 64), mask=fm)
                hi32 = reg.vadds(iot, dt.uint32(32), mask=vl32)
                acc0 = reg.vadd(s0, reg.vgather_reg(s0, hi32), mask=vl32)
                acc1 = reg.vadd(s1, reg.vgather_reg(s1, hi32), mask=vl32)
                is_lo32 = reg.vlts(iot, dt.uint32(32), mask=fm)
                iot_m32 = reg.vbitwise_and(iot, reg.vdups(dt.uint32(31), dtype=dt.uint32), mask=fm)
                acc64 = reg.vselect(acc0, reg.vgather_reg(acc1, iot_m32), cond_mask=is_lo32)
                ss_idx = reg.vselect(
                    reg.vdups(dt.uint32(OUT_C), dtype=dt.uint32),
                    reg.vdups(dt.uint32(32 + OUT_C), dtype=dt.uint32),
                    cond_mask=is_lo32,
                )
                inv_hc = reg.vdiv(
                    reg.vdups(dt.float32(1.0), dtype=dt.float32),
                    reg.vsqrt(
                        reg.vadds(
                            reg.vmuls(reg.vgather_reg(acc64, ss_idx), dt.float32(1.0 / K_FIXED), mask=fm),
                            norm_eps,
                            mask=fm,
                        ),
                        mask=fm,
                    ),
                    mask=fm,
                )
                sc_vec = reg.vselect(
                    reg.vload_broadcast(sc_ub, 0),
                    reg.vselect(
                        reg.vload_broadcast(sc_ub, 1),
                        reg.vload_broadcast(sc_ub, 2),
                        cond_mask=reg.vlts(iot_m32, dt.uint32(8), mask=fm),
                    ),
                    cond_mask=reg.vlts(iot_m32, dt.uint32(4), mask=fm),
                )
                logits64 = reg.vmula(
                    reg.vgather_reg(reg.vload(bs_ub, 0), iot_m32), reg.vmul(acc64, inv_hc, mask=fm), sc_vec, mask=fm
                )
                pre_idx = reg.vadd(
                    reg.vbitwise_and(iot, reg.vdups(dt.uint32(3), dtype=dt.uint32), mask=vl8),
                    reg.vshl(reg.vbitwise_and(iot, reg.vdups(dt.uint32(4), dtype=dt.uint32), mask=vl8), 3, mask=vl8),
                    mask=vl8,
                )
                z0 = reg.vdups(dt.float32(0.0), dtype=dt.float32)
                one = reg.vdups(dt.float32(1.0), dtype=dt.float32)
                reg.vstore(
                    out_pre,
                    0,
                    reg.vadds(
                        reg.vdiv(
                            one,
                            reg.vadds(
                                reg.vexp_sub(z0, reg.vgather_reg(logits64, pre_idx), mask=vl8),
                                dt.float32(1.0),
                                mask=vl8,
                            ),
                            mask=vl8,
                        ),
                        hc_eps,
                        mask=vl8,
                    ),
                    vl8,
                )
                reg.vstore(
                    out_post,
                    0,
                    reg.vmuls(
                        reg.vdiv(
                            one,
                            reg.vadds(
                                reg.vexp_sub(
                                    z0, reg.vgather_reg(logits64, reg.vadds(pre_idx, dt.uint32(4), mask=vl8)), mask=vl8
                                ),
                                dt.float32(1.0),
                                mask=vl8,
                            ),
                            mask=vl8,
                        ),
                        dt.float32(2.0),
                        mask=vl8,
                    ),
                    vl8,
                )
                comb_idx = reg.vadds(
                    reg.vadd(
                        reg.vbitwise_and(iot, reg.vdups(dt.uint32(15), dtype=dt.uint32), mask=vl32),
                        reg.vshl(
                            reg.vbitwise_and(iot, reg.vdups(dt.uint32(16), dtype=dt.uint32), mask=vl32), 1, mask=vl32
                        ),
                        mask=vl32,
                    ),
                    dt.uint32(8),
                    mask=vl32,
                )
                comb_l = reg.vgather_reg(logits64, comb_idx)
                r_s1 = reg.vbitwise_xor(iot, reg.vdups(dt.uint32(1), dtype=dt.uint32), mask=vl32)
                r_s2 = reg.vbitwise_xor(iot, reg.vdups(dt.uint32(2), dtype=dt.uint32), mask=vl32)
                c_s1 = reg.vbitwise_xor(iot, reg.vdups(dt.uint32(4), dtype=dt.uint32), mask=vl32)
                c_s2 = reg.vbitwise_xor(iot, reg.vdups(dt.uint32(8), dtype=dt.uint32), mask=vl32)
                rm1 = reg.vmax(comb_l, reg.vgather_reg(comb_l, r_s1), mask=vl32)
                mv = reg.vexp_sub(comb_l, reg.vmax(rm1, reg.vgather_reg(rm1, r_s2), mask=vl32), mask=vl32)
                p = reg.vadd(mv, reg.vgather_reg(mv, r_s1), mask=vl32)
                mv = reg.vadds(
                    reg.vdiv(mv, reg.vadd(p, reg.vgather_reg(p, r_s2), mask=vl32), mask=vl32), hc_eps, mask=vl32
                )
                q = reg.vadd(mv, reg.vgather_reg(mv, c_s1), mask=vl32)
                mv = reg.vdiv(
                    mv, reg.vadds(reg.vadd(q, reg.vgather_reg(q, c_s2), mask=vl32), hc_eps, mask=vl32), mask=vl32
                )
                for _ in d.range(ITERS_FIXED - 1):
                    p = reg.vadd(mv, reg.vgather_reg(mv, r_s1), mask=vl32)
                    mv = reg.vdiv(
                        mv, reg.vadds(reg.vadd(p, reg.vgather_reg(p, r_s2), mask=vl32), hc_eps, mask=vl32), mask=vl32
                    )
                    q = reg.vadd(mv, reg.vgather_reg(mv, c_s1), mask=vl32)
                    mv = reg.vdiv(
                        mv, reg.vadds(reg.vadd(q, reg.vgather_reg(q, c_s2), mask=vl32), hc_eps, mask=vl32), mask=vl32
                    )
                reg.vstore(out_comb, 0, mv, vl32)
                reg.vmem_bar(mode="vst_vld")

            mem_copy(from_tensor(new_pre_gm, dt.float32, make_layout((8,)), offset=pair_id * 32), out_pre)
            mem_copy(from_tensor(new_post_gm, dt.float32, make_layout((8,)), offset=pair_id * 32), out_post)
            mem_copy(from_tensor(new_comb_gm, dt.float32, make_layout((32,)), offset=pair_id * 128), out_comb)
            vec_pipe_barrier(PIPE.MTE3)

        set_ctrl(saved)

    @host
    def launch(
        x_gm,
        res_gm,
        pre_gm,
        post_gm,
        comb_gm,
        fn_gm,
        scale_gm,
        base_gm,
        gamma_gm,
        scratch_gm,
        new_res_gm,
        new_pre_gm,
        new_post_gm,
        new_comb_gm,
        y_bf16_gm,
        y_fp8_gm,
        y_sf_gm,
        norm_eps: dt.float32,
        hc_eps: dt.float32,
    ):
        neon_mhc_kernel[NUM_BLOCKS](
            x_gm,
            res_gm,
            pre_gm,
            post_gm,
            comb_gm,
            fn_gm,
            scale_gm,
            base_gm,
            gamma_gm,
            scratch_gm,
            new_res_gm,
            new_pre_gm,
            new_post_gm,
            new_comb_gm,
            y_bf16_gm,
            y_fp8_gm,
            y_sf_gm,
            norm_eps,
            hc_eps,
        )

    sp = d.TensorSpec
    sf_shape = (T_FIXED, H_FIXED // 32) if quant_mode != 2 else (GEMM_SF_MIN_BYTES,)
    return d.compile(
        launch,
        sp((T_FIXED, H_FIXED), dt.bfloat16),
        sp((T_FIXED, R_FIXED, H_FIXED), dt.bfloat16),
        sp((T_FIXED, R_FIXED), dt.float32),
        sp((T_FIXED, R_FIXED), dt.float32),
        sp((T_FIXED, R_FIXED, R_FIXED), dt.float32),
        sp((OUT_C, K_FIXED), dt.float32),
        sp((3,), dt.float32),
        sp((OUT_C,), dt.float32),
        sp((H_FIXED,), dt.bfloat16),
        sp((SCRATCH_FLOATS,), dt.float32),
        sp((T_FIXED, R_FIXED, H_FIXED), dt.bfloat16),
        sp((T_FIXED, R_FIXED), dt.float32),
        sp((T_FIXED, R_FIXED), dt.float32),
        sp((T_FIXED, R_FIXED, R_FIXED), dt.float32),
        sp((T_FIXED, H_FIXED), dt.bfloat16),
        sp((T_FIXED, H_FIXED), dt.float8_e4m3fn),
        sp(sf_shape, dt.uint8),
        dt.float32,
        dt.float32,
    )


def run_mhc_into(
    x: torch.Tensor,
    residual: torch.Tensor,
    pre: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    projection: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    gamma: torch.Tensor,
    norm_eps: float,
    hc_eps: float,
    new_residual: torch.Tensor,
    y_bf16: torch.Tensor,
    new_post: torch.Tensor,
    new_comb: torch.Tensor,
    new_pre: torch.Tensor,
    *,
    scratch: torch.Tensor,
    out_fp8: torch.Tensor | None = None,
    out_scale: torch.Tensor | None = None,
    out_gemm_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    """Update six [4, 5120] residuals using caller-owned scratch and outputs."""
    if out_fp8 is None:
        quant_mode = 0
        fp8_arg = x.new_empty((6, H_FIXED), dtype=torch.float8_e4m3fn)
        sf_arg = x.new_empty((6, H_FIXED // 32), dtype=torch.uint8)
    elif out_scale is not None:
        quant_mode = 1
        fp8_arg = out_fp8
        sf_arg = out_scale.view(torch.uint8)
    else:
        assert out_gemm_scale is not None
        quant_mode = 2
        fp8_arg = out_fp8
        sf_arg = out_gemm_scale.as_strided((GEMM_SF_COLS * GEMM_SF_COL_STRIDE,), (1,)).view(torch.uint8)

    program = compile_mhc(quant_mode)
    program(
        x.contiguous(),
        residual.contiguous(),
        pre.contiguous(),
        post.contiguous(),
        comb.contiguous(),
        projection.data,
        scale.data,
        base.data,
        gamma.data,
        scratch,
        new_residual,
        new_pre,
        new_post,
        new_comb,
        y_bf16,
        fp8_arg,
        sf_arg,
        float(norm_eps),
        float(hc_eps),
    )
    return new_residual, y_bf16, new_post, new_comb, new_pre
