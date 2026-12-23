# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Pure-AIV 43-core single-barrier Fused HcPre + RMSNorm (+ MXFP8 gemm_sf) kernel.

Replaces npu_hc_pre_v3 + RmsNorm + per_token_cast/DynamicMxQuant at Target L0,
Engram L1, Engram L14, and DSpark L0 (4 sites/step). Supports T in (5, 6), R=4,
H=5120, sinkhorn_iters=20, emit_qkv in (False, True) with 128B-aligned stride=32
column-major int16 scales directly consumed by the TP8 QKV prelude.

"""

from functools import cache
from typing import Any

import torch

from .._internal.core_grid import TRACK_F_GRID, CoreGrid, stream_grid
from .._internal.sync_contract import STANDALONE_HC_GATE_READY, STANDALONE_HC_REDUCE_READY

SUPPORTED_TOKENS = (5, 6)
R_FIXED = 4
H_FIXED = 5120
K_FIXED = R_FIXED * H_FIXED  # 20480
OUT_C = R_FIXED * (R_FIXED + 2)  # 24
ITERS_FIXED = 20

NUM_WORKERS = 40
W_COLS = H_FIXED // NUM_WORKERS  # 128 = 2 x 64 lanes
NUM_SINK = 3
NUM_BLOCKS = NUM_WORKERS + NUM_SINK  # 43 <= 64 AIVs
PART_STRIDE = 32
MAX_T = 6
RMS_OFF_FLOATS = MAX_T * NUM_WORKERS * PART_STRIDE  # 7680
SCRATCH_FLOATS = RMS_OFF_FLOATS + NUM_WORKERS * 8 + 64  # 8064 (~32 KB)

GEMM_SF_UB_STRIDE = 32
GEMM_SF_COLS = H_FIXED // 64  # 80
GEMM_SF_BYTES = GEMM_SF_COLS * GEMM_SF_UB_STRIDE * 2  # 5120 B (128 B / worker)

CACHE_BYPASS = 4
FP4_CTRL_CLEAR_MASK = (1 << 60) | (1 << 48)


@cache
def compile_initial_hc_pre_norm(
    num_tokens: int,
    emit_qkv: bool,
    initial: int = 0,
    wide: bool = False,
    image_base: int = 0,
    image_count: int = 0,
) -> Any:
    if num_tokens not in SUPPORTED_TOKENS:
        raise ValueError(f"Unsupported num_tokens={num_tokens}; expected one of {SUPPORTED_TOKENS}")
    t_dim = int(num_tokens)
    if image_base == 0 and image_count == 0:
        from .._internal import ascendc

        if initial == 0 and not emit_qkv:
            aot = ascendc.program(f"hc_pre_t{t_dim}")
            if aot is not None:
                return aot
        elif emit_qkv and ((t_dim == 6 and initial in (1, 3)) or (t_dim == 5 and initial == 2)):
            aot = ascendc.program(f"hc_boot_t{t_dim}_m{initial}_{'i64' if wide else 'i32'}")
            if aot is not None:
                return aot

    import cannbotdsl as d
    from cannbotdsl import (
        PIPE,
        Buffer,
        Constexpr,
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
    def _quant_dual_group(y_f32, q_fp8, sf_u8, n_vec64: Constexpr[int]):
        with vf(mode="simd"):
            all32 = reg.full_mask()
            first, _ = reg.update_mask(32, elem_bits=32)
            idx = reg.varange(dt.uint32(0), dt.uint32)
            high = reg.vadds(
                reg.vbitwise_and(idx, reg.vdups(dt.uint32(31), dtype=dt.uint32), mask=all32), dt.uint32(32), mask=all32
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

    @jit
    def _pre_norm_body(
        res_gm: Tensor,
        pre_gm: Tensor,
        fn_gm: Tensor,
        scale_gm: Tensor,
        base_gm: Tensor,
        gamma_gm: Tensor,
        scratch_gm: Tensor,
        new_pre_gm: Tensor,
        new_post_gm: Tensor,
        new_comb_gm: Tensor,
        y_bf16_gm: Tensor,
        y_fp8_gm: Tensor,
        y_sf_gm: Tensor,
        initial_gm: Tensor,
        ids_gm: Tensor,
        mask_gm: Tensor,
        supplied_gm: Tensor,
        use_table_gm: Tensor,
        norm_eps: dt.float32,
        hc_eps: dt.float32,
    ):
        aiv = dt.int64(get_block_idx())
        saved = get_ctrl()
        set_ctrl(saved & ~FP4_CTRL_CLEAR_MASK)

        h_in_ub = Buffer(MemLoc.UB, dt.float32, make_layout((t_dim * W_COLS,)))
        gamma_ub = Buffer(MemLoc.UB, dt.bfloat16, make_layout((W_COLS,)))
        sc_ub = Buffer(MemLoc.UB, dt.float32, make_layout((8,)))
        bs_ub = Buffer(MemLoc.UB, dt.float32, make_layout((32,)))

        if aiv < NUM_WORKERS:
            c_off = aiv * W_COLS
            res_ub = Buffer(MemLoc.UB, dt.bfloat16, make_layout((t_dim * R_FIXED, W_COLS)))
            pre_ub = Buffer(MemLoc.UB, dt.float32, make_layout((32,)))
            if d.const_expr(initial == 0):
                mem_copy(res_ub, res_gm.reshape(t_dim * R_FIXED, H_FIXED)[0 : t_dim * R_FIXED, c_off : c_off + W_COLS])
                mem_copy(pre_ub[0 : t_dim * R_FIXED], from_tensor(pre_gm, dt.float32, make_layout((t_dim * R_FIXED,))))
            elif d.const_expr(initial == 1):
                mem_copy(res_ub[0:t_dim, 0:W_COLS], initial_gm[0:t_dim, c_off : c_off + W_COLS])
            elif d.const_expr(initial == 3):
                if use_table_gm[0] == 0:
                    mem_copy(res_ub[0:t_dim, 0:W_COLS], supplied_gm[0:t_dim, c_off : c_off + W_COLS])
                else:
                    for row in range(t_dim):
                        token = dt.int64(ids_gm[row])
                        if token >= 0 and token < 129280:
                            mem_copy(
                                res_ub[row : row + 1, 0:W_COLS], initial_gm[token : token + 1, c_off : c_off + W_COLS]
                            )
                        else:
                            with vf(mode="simd"):
                                m, _ = reg.update_mask(128, elem_bits=16)
                                zero = reg.vdups(dt.bfloat16(0.0), dtype=dt.bfloat16)
                                reg.vstore(res_ub.reshape(t_dim * R_FIXED * W_COLS), row * W_COLS, zero, m)
                                reg.vmem_bar(mode="vst_vld")
            else:
                for row in range(t_dim):
                    token = dt.int64(ids_gm[row])
                    if token >= 0 and token < 129280:
                        mem_copy(res_ub[row : row + 1, 0:W_COLS], initial_gm[token : token + 1, c_off : c_off + W_COLS])
                    else:
                        with vf(mode="simd"):
                            m, _ = reg.update_mask(128, elem_bits=16)
                            zero = reg.vdups(dt.bfloat16(0.0), dtype=dt.bfloat16)
                            reg.vstore(res_ub.reshape(t_dim * R_FIXED * W_COLS), row * W_COLS, zero, m)
                            reg.vmem_bar(mode="vst_vld")
            mem_copy(gamma_ub, gamma_gm[c_off : c_off + W_COLS])
            vec_pipe_barrier(PIPE.ALL)

            fn_ub = Buffer(MemLoc.UB, dt.float32, make_layout((R_FIXED * OUT_C, W_COLS)))
            src = from_tensor(
                fn_gm, dt.float32, make_layout((OUT_C * R_FIXED, W_COLS), stride=(H_FIXED, 1)), offset=c_off * 4
            )
            mem_copy(fn_ub, src, options=copy_options(l2_cache_ctl=CACHE_BYPASS))

            if d.const_expr(initial != 0):
                with vf(mode="simd"):
                    vl = reg.create_mask("vl32", elem_bits=32)
                    idx = reg.varange(dt.uint32(0), dt.uint32)
                    group = reg.vbitwise_and(idx, reg.vdups(dt.uint32(3), dtype=dt.uint32), mask=vl)
                    a = reg.vdups(dt.float32(1.0), dtype=dt.float32)
                    b = reg.vdups(dt.float32(0.0), dtype=dt.float32)
                    reg.vstore(pre_ub, 0, reg.vselect(a, b, cond_mask=reg.veqs(group, dt.uint32(0), mask=vl)), vl)
                    reg.vmem_bar(mode="vst_vld")
                # Each channel is the same original embedding, still rounded at BF16.
                for branch in range(R_FIXED):
                    target = from_tensor(
                        res_gm,
                        dt.bfloat16,
                        make_layout((t_dim, W_COLS), stride=(K_FIXED, 1)),
                        offset=(branch * H_FIXED + c_off) * 2,
                    )
                    mem_copy(target, res_ub[0:t_dim, 0:W_COLS])
            nr_f32 = Buffer(MemLoc.UB, dt.float32, make_layout((R_FIXED * t_dim * W_COLS,)))
            part_ub = Buffer(MemLoc.UB, dt.float32, make_layout((t_dim * PART_STRIDE,)))
            rms_out_ub = Buffer(MemLoc.UB, dt.float32, make_layout((8,)))
            res_f = res_ub.reshape(t_dim * R_FIXED * W_COLS)

            with vf(mode="simd"):
                fm = reg.full_mask()
                z0 = reg.vdups(dt.float32(0.0), dtype=dt.float32)
                reg.vstore(rms_out_ub, 0, z0, reg.create_mask("vl8", elem_bits=32))
                for t in d.range(t_dim):
                    t_x = t * W_COLS
                    t_r = t * R_FIXED * W_COLS
                    h_lo, h_hi, ss_hc = z0, z0, z0
                    for r in range(R_FIXED):
                        col_res = t_r + r * W_COLS
                        if d.const_expr(initial != 0):
                            col_res = t_x
                        r_lo = reg.vcast(
                            reg.vload_unpack(res_f, col_res + 0, unpack_mode=reg.UnpackMode.B16_TO_B32),
                            dt.float32,
                            mask=fm,
                        )
                        r_hi = reg.vcast(
                            reg.vload_unpack(res_f, col_res + 64, unpack_mode=reg.UnpackMode.B16_TO_B32),
                            dt.float32,
                            mask=fm,
                        )
                        nr_off = (r * t_dim + t) * W_COLS
                        reg.vstore(nr_f32, nr_off + 0, r_lo, fm)
                        reg.vstore(nr_f32, nr_off + 64, r_hi, fm)
                        ss_hc = reg.vmula(reg.vmula(ss_hc, r_lo, r_lo, mask=fm), r_hi, r_hi, mask=fm)
                        pr = reg.vload_broadcast(pre_ub, t * 4 + r)
                        h_lo = reg.vmula(h_lo, r_lo, pr, mask=fm)
                        h_hi = reg.vmula(h_hi, r_hi, pr, mask=fm)
                    h_lo = reg.vcast(
                        reg.vcast(h_lo, dt.bfloat16, mask=fm, rounding=RoundingMode.RN), dt.float32, mask=fm
                    )
                    h_hi = reg.vcast(
                        reg.vcast(h_hi, dt.bfloat16, mask=fm, rounding=RoundingMode.RN), dt.float32, mask=fm
                    )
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
                from_tensor(scratch_gm, dt.float32, make_layout((8,)), offset=(RMS_OFF_FLOATS + aiv * 8) * 4),
                rms_out_ub,
            )
            vec_pipe_barrier(PIPE.ALL)
            fn_f = fn_ub.reshape(R_FIXED * OUT_C * W_COLS)

            with vf(mode="simd"):
                fm = reg.full_mask()
                for o in d.range(OUT_C, unroll=2):
                    fo0 = o * (R_FIXED * W_COLS)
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
                    a5 = a4
                    if d.const_expr(t_dim == 6):
                        a5 = reg.vmula(
                            reg.vmul(reg.vload(nr_f32, 5 * W_COLS), f0_lo, mask=fm),
                            reg.vload(nr_f32, 5 * W_COLS + 64),
                            f0_hi,
                            mask=fm,
                        )
                    for r in d.range(1, R_FIXED):
                        fo = (o * R_FIXED + r) * W_COLS
                        f_lo, f_hi = reg.vload(fn_f, fo), reg.vload(fn_f, fo + 64)
                        rb = r * t_dim * W_COLS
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
                        if d.const_expr(t_dim == 6):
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
                    if d.const_expr(t_dim == 6):
                        reg.vstore_first(part_ub, 5 * PART_STRIDE + o, reg.vreduce_sum(a5, mask=fm))
                reg.vmem_bar(mode="vst_vld")

            dst_hc = from_tensor(
                scratch_gm,
                dt.float32,
                make_layout((t_dim, PART_STRIDE), stride=(NUM_WORKERS * PART_STRIDE, 1)),
                offset=aiv * PART_STRIDE * 4,
            )
            mem_copy(dst_hc, part_ub.reshape(t_dim, PART_STRIDE))
        else:
            if d.const_expr(initial != 0):
                if aiv == NUM_WORKERS:
                    mix = Buffer(MemLoc.UB, dt.float32, make_layout((32,)))
                    mask = Buffer(MemLoc.UB, dt.uint8, make_layout((32,)))
                    if d.const_expr(image_count != 0):
                        for k in range(t_dim):
                            v = dt.int64(ids_gm[k])
                            mask[k] = dt.uint8(0)
                            if v >= image_base and v < image_base + image_count:
                                mask[k] = dt.uint8(1)
                    with vf(mode="simd"):
                        fm = reg.full_mask()
                        vl = reg.create_mask("vl32", elem_bits=32)
                        idx = reg.varange(dt.uint32(0), dt.uint32)
                        group = reg.vbitwise_and(idx, reg.vdups(dt.uint32(3), dtype=dt.uint32), mask=vl)
                        a = reg.vdups(dt.float32(1.0), dtype=dt.float32)
                        b = reg.vdups(dt.float32(0.0), dtype=dt.float32)
                        reg.vstore(mix, 0, reg.vselect(a, b, cond_mask=reg.veqs(group, dt.uint32(0), mask=vl)), vl)
                        reg.vmem_bar(mode="vst_vld")
                    vec_pipe_barrier(PIPE.ALL)
                    mem_copy(pre_gm.reshape(t_dim * R_FIXED), mix[0 : t_dim * R_FIXED])
                    if d.const_expr(image_count != 0):
                        mem_copy(mask_gm, mask[0:t_dim])
            mem_copy(sc_ub[0:3], scale_gm[0:3])
            mem_copy(bs_ub[0:OUT_C], base_gm[0:OUT_C])
            vec_pipe_barrier(PIPE.ALL)

        sync0 = BlockSync("all_vec_to_vec", flag_id=STANDALONE_HC_REDUCE_READY)
        sync0.arrive(PIPE.MTE3)
        sync0.wait(PIPE.MTE2)

        if aiv < NUM_WORKERS:
            c_off = aiv * W_COLS
            rms_all = Buffer(MemLoc.UB, dt.float32, make_layout((NUM_WORKERS * 8,)))
            mem_copy(
                rms_all, from_tensor(scratch_gm, dt.float32, make_layout((NUM_WORKERS * 8,)), offset=RMS_OFF_FLOATS * 4)
            )
            vec_pipe_barrier(PIPE.ALL)

            y_bf_ub = Buffer(MemLoc.UB, dt.bfloat16, make_layout((t_dim, W_COLS)))
            y_f32_ub = Buffer(MemLoc.UB, dt.float32, make_layout((t_dim * W_COLS,)))
            inv_rms_ub = Buffer(MemLoc.UB, dt.float32, make_layout((8,)))
            ybf_f = y_bf_ub.reshape(t_dim * W_COLS)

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
                for t in d.range(t_dim):
                    ir = reg.vload_broadcast(inv_rms_ub, t)
                    h_lo = reg.vmul(reg.vmul(reg.vload(h_in_ub, t * W_COLS + 0), ir, mask=fm), g_lo, mask=fm)
                    h_hi = reg.vmul(reg.vmul(reg.vload(h_in_ub, t * W_COLS + 64), ir, mask=fm), g_hi, mask=fm)
                    bf_lo = reg.vcast(h_lo, dt.bfloat16, mask=fm, rounding=RoundingMode.RN)
                    bf_hi = reg.vcast(h_hi, dt.bfloat16, mask=fm, rounding=RoundingMode.RN)
                    reg.vstore_pack(ybf_f, t * W_COLS + 0, bf_lo, fm, pack_mode=reg.PackMode.B32_TO_B16)
                    reg.vstore_pack(ybf_f, t * W_COLS + 64, bf_hi, fm, pack_mode=reg.PackMode.B32_TO_B16)
                    if d.const_expr(emit_qkv):
                        reg.vstore(y_f32_ub, t * W_COLS + 0, reg.vcast(bf_lo, dt.float32, mask=fm), fm)
                        reg.vstore(y_f32_ub, t * W_COLS + 64, reg.vcast(bf_hi, dt.float32, mask=fm), fm)
                reg.vmem_bar(mode="vst_vld")

            mem_copy(y_bf16_gm[0:t_dim, c_off : c_off + W_COLS], y_bf_ub)

            if d.const_expr(emit_qkv):
                q_ub = Buffer(MemLoc.UB, dt.float8_e4m3fn, make_layout((t_dim, W_COLS)))
                sf_ub = Buffer(MemLoc.UB, dt.uint8, make_layout((32,)))
                gsf_out = Buffer(MemLoc.UB, dt.int16, make_layout((2, GEMM_SF_UB_STRIDE)))
                _quant_dual_group(y_f32_ub, q_ub.reshape(t_dim * W_COLS), sf_ub, t_dim * 2)
                vec_pipe_barrier(PIPE.ALL)
                mem_copy(y_fp8_gm[0:t_dim, c_off : c_off + W_COLS], q_ub)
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
                vec_pipe_barrier(PIPE.ALL)
                target = from_tensor(y_sf_gm, dt.int16, make_layout((2, GEMM_SF_UB_STRIDE)), offset=aiv * 128)
                mem_copy(target, gsf_out)
            vec_pipe_barrier(PIPE.MTE3)
        else:
            pair_id = aiv - NUM_WORKERS
            tok0 = pair_id * 2
            p_pair = Buffer(MemLoc.UB, dt.float32, make_layout((2 * NUM_WORKERS * PART_STRIDE,)))
            if d.const_expr(t_dim == 6):
                mem_copy(
                    p_pair,
                    from_tensor(
                        scratch_gm,
                        dt.float32,
                        make_layout((2 * NUM_WORKERS * PART_STRIDE,)),
                        offset=tok0 * NUM_WORKERS * PART_STRIDE * 4,
                    ),
                )
            else:
                if pair_id < 2:
                    mem_copy(
                        p_pair,
                        from_tensor(
                            scratch_gm,
                            dt.float32,
                            make_layout((2 * NUM_WORKERS * PART_STRIDE,)),
                            offset=tok0 * NUM_WORKERS * PART_STRIDE * 4,
                        ),
                    )
                else:
                    one_tok = NUM_WORKERS * PART_STRIDE
                    mem_copy(
                        p_pair[0:one_tok],
                        from_tensor(scratch_gm, dt.float32, make_layout((one_tok,)), offset=4 * one_tok * 4),
                    )
                    mem_copy(
                        p_pair[one_tok : 2 * one_tok],
                        from_tensor(scratch_gm, dt.float32, make_layout((one_tok,)), offset=4 * one_tok * 4),
                    )
            vec_pipe_barrier(PIPE.ALL)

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

            if d.const_expr(t_dim == 6):
                mem_copy(from_tensor(new_pre_gm, dt.float32, make_layout((8,)), offset=pair_id * 32), out_pre)
                mem_copy(from_tensor(new_post_gm, dt.float32, make_layout((8,)), offset=pair_id * 32), out_post)
                mem_copy(from_tensor(new_comb_gm, dt.float32, make_layout((32,)), offset=pair_id * 128), out_comb)
            else:
                if pair_id < 2:
                    mem_copy(from_tensor(new_pre_gm, dt.float32, make_layout((8,)), offset=pair_id * 32), out_pre)
                    mem_copy(from_tensor(new_post_gm, dt.float32, make_layout((8,)), offset=pair_id * 32), out_post)
                    mem_copy(from_tensor(new_comb_gm, dt.float32, make_layout((32,)), offset=pair_id * 128), out_comb)
                else:
                    mem_copy(from_tensor(new_pre_gm, dt.float32, make_layout((4,)), offset=4 * 16), out_pre[:4])
                    mem_copy(from_tensor(new_post_gm, dt.float32, make_layout((4,)), offset=4 * 16), out_post[:4])
                    mem_copy(from_tensor(new_comb_gm, dt.float32, make_layout((16,)), offset=4 * 64), out_comb[:16])
            vec_pipe_barrier(PIPE.MTE3)

        set_ctrl(saved)

    @kernel(schedmode=1)
    def neon_hc_pre_norm_kernel(
        res_gm: Tensor,
        pre_gm: Tensor,
        fn_gm: Tensor,
        scale_gm: Tensor,
        base_gm: Tensor,
        gamma_gm: Tensor,
        scratch_gm: Tensor,
        new_pre_gm: Tensor,
        new_post_gm: Tensor,
        new_comb_gm: Tensor,
        y_bf16_gm: Tensor,
        y_fp8_gm: Tensor,
        y_sf_gm: Tensor,
        norm_eps: dt.float32,
        hc_eps: dt.float32,
    ):
        _pre_norm_body(
            res_gm,
            pre_gm,
            fn_gm,
            scale_gm,
            base_gm,
            gamma_gm,
            scratch_gm,
            new_pre_gm,
            new_post_gm,
            new_comb_gm,
            y_bf16_gm,
            y_fp8_gm,
            y_sf_gm,
            gamma_gm,
            pre_gm,
            y_sf_gm,
            gamma_gm,
            pre_gm,
            norm_eps,
            hc_eps,
        )

    @kernel(schedmode=1)
    def _hc_boot_kernel(
        res_gm: Tensor,
        pre_gm: Tensor,
        fn_gm: Tensor,
        scale_gm: Tensor,
        base_gm: Tensor,
        gamma_gm: Tensor,
        scratch_gm: Tensor,
        new_pre_gm: Tensor,
        new_post_gm: Tensor,
        new_comb_gm: Tensor,
        y_bf16_gm: Tensor,
        y_fp8_gm: Tensor,
        y_sf_gm: Tensor,
        initial_gm: Tensor,
        ids_gm: Tensor,
        mask_gm: Tensor,
        supplied_gm: Tensor,
        use_table_gm: Tensor,
        norm_eps: dt.float32,
        hc_eps: dt.float32,
    ):
        _pre_norm_body(
            res_gm,
            pre_gm,
            fn_gm,
            scale_gm,
            base_gm,
            gamma_gm,
            scratch_gm,
            new_pre_gm,
            new_post_gm,
            new_comb_gm,
            y_bf16_gm,
            y_fp8_gm,
            y_sf_gm,
            initial_gm,
            ids_gm,
            mask_gm,
            supplied_gm,
            use_table_gm,
            norm_eps,
            hc_eps,
        )

    @host
    def launch(
        res_gm,
        pre_gm,
        fn_gm,
        scale_gm,
        base_gm,
        gamma_gm,
        scratch_gm,
        new_pre_gm,
        new_post_gm,
        new_comb_gm,
        y_bf16_gm,
        y_fp8_gm,
        y_sf_gm,
        norm_eps: dt.float32,
        hc_eps: dt.float32,
    ):
        neon_hc_pre_norm_kernel[NUM_BLOCKS](
            res_gm,
            pre_gm,
            fn_gm,
            scale_gm,
            base_gm,
            gamma_gm,
            scratch_gm,
            new_pre_gm,
            new_post_gm,
            new_comb_gm,
            y_bf16_gm,
            y_fp8_gm,
            y_sf_gm,
            norm_eps,
            hc_eps,
        )

    @host
    def boot(
        res_gm,
        pre_gm,
        fn_gm,
        scale_gm,
        base_gm,
        gamma_gm,
        scratch_gm,
        new_pre_gm,
        new_post_gm,
        new_comb_gm,
        y_bf16_gm,
        y_fp8_gm,
        y_sf_gm,
        initial_gm,
        ids_gm,
        mask_gm,
        supplied_gm,
        use_table_gm,
        norm_eps: dt.float32,
        hc_eps: dt.float32,
    ):
        _hc_boot_kernel[NUM_BLOCKS](
            res_gm,
            pre_gm,
            fn_gm,
            scale_gm,
            base_gm,
            gamma_gm,
            scratch_gm,
            new_pre_gm,
            new_post_gm,
            new_comb_gm,
            y_bf16_gm,
            y_fp8_gm,
            y_sf_gm,
            initial_gm,
            ids_gm,
            mask_gm,
            supplied_gm,
            use_table_gm,
            norm_eps,
            hc_eps,
        )

    if initial:
        sp = d.TensorSpec
        return d.compile(
            boot,
            sp((t_dim, R_FIXED, H_FIXED), dt.bfloat16),
            sp((t_dim, R_FIXED), dt.float32),
            sp((OUT_C, K_FIXED), dt.float32),
            sp((3,), dt.float32),
            sp((OUT_C,), dt.float32),
            sp((H_FIXED,), dt.bfloat16),
            sp((SCRATCH_FLOATS,), dt.float32),
            sp((t_dim, R_FIXED), dt.float32),
            sp((t_dim, R_FIXED), dt.float32),
            sp((t_dim, R_FIXED, R_FIXED), dt.float32),
            sp((t_dim, H_FIXED), dt.bfloat16),
            sp((t_dim, H_FIXED), dt.float8_e4m3fn),
            sp((GEMM_SF_BYTES,), dt.uint8),
            sp((129280 if initial in (2, 3) else t_dim, H_FIXED), dt.bfloat16),
            sp((t_dim,), dt.int64 if wide else dt.int32),
            sp((t_dim,), dt.uint8),
            sp((t_dim, H_FIXED), dt.bfloat16),
            sp((1,), dt.int32),
            dt.float32,
            dt.float32,
        )

    sp = d.TensorSpec
    return d.compile(
        launch,
        sp((t_dim, R_FIXED, H_FIXED), dt.bfloat16),
        sp((t_dim, R_FIXED), dt.float32),
        sp((OUT_C, K_FIXED), dt.float32),
        sp((3,), dt.float32),
        sp((OUT_C,), dt.float32),
        sp((H_FIXED,), dt.bfloat16),
        sp((SCRATCH_FLOATS,), dt.float32),
        sp((t_dim, R_FIXED), dt.float32),
        sp((t_dim, R_FIXED), dt.float32),
        sp((t_dim, R_FIXED, R_FIXED), dt.float32),
        sp((t_dim, H_FIXED), dt.bfloat16),
        sp((t_dim, H_FIXED), dt.float8_e4m3fn),
        sp((GEMM_SF_BYTES,), dt.uint8),
        dt.float32,
        dt.float32,
    )


def run_initial_hc_pre_norm(
    hidden_states: torch.Tensor,
    pre_mix: torch.Tensor,
    projection: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    gamma: torch.Tensor,
    norm_eps: float,
    hc_eps: float,
    y_bf16: torch.Tensor,
    new_post: torch.Tensor,
    new_comb: torch.Tensor,
    new_pre: torch.Tensor,
    *,
    scratch: torch.Tensor,
    out_fp8: torch.Tensor | None = None,
    out_gemm_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    """Run initial HC for five or six rows into caller-owned output and scratch."""
    t_dim = int(hidden_states.shape[0])
    emit_qkv = out_fp8 is not None
    if emit_qkv:
        assert out_gemm_scale is not None
        fp8_arg = out_fp8
        sf_arg = out_gemm_scale.as_strided((GEMM_SF_COLS * GEMM_SF_UB_STRIDE,), (1,)).view(torch.uint8)
    else:
        fp8_arg = hidden_states.new_empty((t_dim, H_FIXED), dtype=torch.float8_e4m3fn)
        sf_arg = hidden_states.new_empty((GEMM_SF_BYTES,), dtype=torch.uint8)

    program = compile_initial_hc_pre_norm(t_dim, emit_qkv)
    program(
        hidden_states.contiguous(),
        pre_mix.contiguous(),
        projection.data,
        scale.data,
        base.data,
        gamma.data,
        scratch,
        new_pre,
        new_post,
        new_comb,
        y_bf16,
        fp8_arg,
        sf_arg,
        float(norm_eps),
        float(hc_eps),
    )

    return y_bf16, new_post, new_comb, new_pre


def run_hc_boot(
    source: torch.Tensor,
    input_ids: torch.Tensor,
    projection: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    gamma: torch.Tensor,
    norm_eps: float,
    hc_eps: float,
    *,
    num_tokens: int,
    emit_qkv: bool,
    initial_mode: int,
    scratch: torch.Tensor,
    supplied: torch.Tensor | None = None,
    use_table: torch.Tensor | None = None,
    image_base: int = 0,
    image_count: int = 0,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Fuse token embedding / initial HC expand, image mask, HcPre, RMSNorm and optional MXFP8."""
    if num_tokens not in SUPPORTED_TOKENS:
        raise ValueError(f"Unsupported num_tokens={num_tokens}; expected one of {SUPPORTED_TOKENS}")
    if initial_mode not in (1, 2, 3):
        raise ValueError(f"Unsupported initial_mode={initial_mode}; expected 1, 2, or 3")
    if input_ids.dtype not in (torch.int32, torch.int64):
        raise TypeError("Expected int32 or int64 input_ids")
    residual = source.new_empty((num_tokens, R_FIXED, H_FIXED))
    pre_mix = source.new_empty((num_tokens, R_FIXED), dtype=torch.float32)
    mask = input_ids.new_empty((num_tokens,), dtype=torch.bool)
    y_bf16 = source.new_empty((num_tokens, H_FIXED))
    new_pre = torch.empty_like(pre_mix)
    new_post = torch.empty_like(pre_mix)
    new_comb = pre_mix.new_empty((num_tokens, R_FIXED, R_FIXED))
    fp8 = y_bf16.new_empty((num_tokens, H_FIXED), dtype=torch.float8_e4m3fn)
    sf = y_bf16.new_empty((GEMM_SF_BYTES,), dtype=torch.uint8)
    supplied_arg = y_bf16 if supplied is None else supplied
    selector_arg = mask[:4].view(torch.int32) if use_table is None else use_table
    program = compile_initial_hc_pre_norm(
        num_tokens,
        emit_qkv,
        initial_mode,
        input_ids.dtype == torch.int64,
        image_base,
        image_count,
    )
    program(
        residual,
        pre_mix,
        projection.data,
        scale.data,
        base.data,
        gamma.data,
        scratch,
        new_pre,
        new_post,
        new_comb,
        y_bf16,
        fp8,
        sf,
        source.data,
        input_ids,
        mask.view(torch.uint8),
        supplied_arg,
        selector_arg,
        float(norm_eps),
        float(hc_eps),
    )
    if emit_qkv:
        gemm_sf = sf.view(torch.int16).view(GEMM_SF_COLS, GEMM_SF_UB_STRIDE).T[:num_tokens]
        return residual, pre_mix, mask, y_bf16, new_pre, new_post, new_comb, fp8, gemm_sf
    return residual, pre_mix, mask, y_bf16, new_pre, new_post, new_comb, None, None


@cache
def compile_gate_hc(with_post: bool = True, grid: CoreGrid = TRACK_F_GRID):
    from .._internal import ascendc

    aot = ascendc.program("hc_gate_post" if with_post else "hc_gate_nopost", grid)
    if aot is not None:
        return aot
    t_dim = 6
    workers = grid.num_aiv
    gate_workers = workers - NUM_WORKERS
    emit_qkv = True
    import cannbotdsl as d
    from cannbotdsl import (
        PIPE,
        Buffer,
        Constexpr,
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
    def _quant_dual_group(y_f32, q_fp8, sf_u8, n_vec64: Constexpr[int]):
        with vf(mode="simd"):
            all32 = reg.full_mask()
            first, _ = reg.update_mask(32, elem_bits=32)
            idx = reg.varange(dt.uint32(0), dt.uint32)
            high = reg.vadds(
                reg.vbitwise_and(idx, reg.vdups(dt.uint32(31), dtype=dt.uint32), mask=all32), dt.uint32(32), mask=all32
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

    @jit
    def _compute_gate(
        gidx: dt.int64,
        res: Tensor,
        kv: Tensor,
        q: Tensor,
        k: Tensor,
        slot: Tensor,
        eps: dt.float32,
        ff: Tensor,
        post_gm: Tensor,
        comb_gm: Tensor,
        mask_gm: Tensor,
        result: Tensor,
    ):
        i = gidx // 4
        r = gidx % 4
        h = Buffer(MemLoc.UB, dt.bfloat16, make_layout((5120,)))
        key = Buffer(MemLoc.UB, dt.bfloat16, make_layout((5120,)))
        wq = Buffer(MemLoc.UB, dt.bfloat16, make_layout((5120,)))
        wk = Buffer(MemLoc.UB, dt.bfloat16, make_layout((5120,)))
        row = Buffer(MemLoc.UB, dt.bfloat16, make_layout((5 * 5120,)))
        cmb = Buffer(MemLoc.UB, dt.float32, make_layout((16,)))
        add = Buffer(MemLoc.UB, dt.float32, make_layout((8,)))
        val = Buffer(MemLoc.UB, dt.bfloat16, make_layout((5120,)))
        if d.const_expr(with_post):
            mem_copy(row[0:20480], from_tensor(res, dt.bfloat16, make_layout((20480,)), offset=i * 40960))
            mem_copy(row[20480:25600], from_tensor(ff, dt.bfloat16, make_layout((5120,)), offset=i * 10240))
            mem_copy(cmb, from_tensor(comb_gm, dt.float32, make_layout((16,)), offset=i * 64))
            mem_copy(add[:4], from_tensor(post_gm, dt.float32, make_layout((4,)), offset=i * 16))
        else:
            mem_copy(h, from_tensor(res, dt.bfloat16, make_layout((5120,)), offset=gidx * 10240))
        mem_copy(val, from_tensor(kv, dt.bfloat16, make_layout((5120,)), offset=(i * 5 + 4) * 10240))
        mem_copy(key, from_tensor(kv, dt.bfloat16, make_layout((5120,)), offset=(gidx + i) * 10240))
        mem_copy(wq, from_tensor(q, dt.bfloat16, make_layout((5120,)), offset=r * 10240))
        mem_copy(wk, from_tensor(k, dt.bfloat16, make_layout((5120,)), offset=r * 10240))
        vec_pipe_barrier(PIPE.ALL)
        with vf(mode="simd"):
            fm = reg.full_mask()
            s0 = reg.vdups(dt.float32(0.0), dtype=dt.float32)
            s1 = s0
            s2 = s0
            if d.const_expr(with_post):
                c0 = reg.vload_broadcast(cmb, r)
                c3 = reg.vload_broadcast(cmb, 12 + r)
                c1 = reg.vload_broadcast(cmb, 4 + r)
                c2 = reg.vload_broadcast(cmb, 8 + r)
                p = reg.vload_broadcast(add, r)
            for j in d.range(0, 5120, 64, unroll=2):
                if d.const_expr(with_post):
                    old0 = reg.vcast(
                        reg.vload_unpack(row, j, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=fm
                    )
                    old3 = reg.vcast(
                        reg.vload_unpack(row, 15360 + j, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=fm
                    )
                    old1 = reg.vcast(
                        reg.vload_unpack(row, 5120 + j, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=fm
                    )
                    old2 = reg.vcast(
                        reg.vload_unpack(row, 10240 + j, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=fm
                    )
                    fx = reg.vcast(
                        reg.vload_unpack(row, 20480 + j, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=fm
                    )
                    x0 = reg.vmul(old0, c0, mask=fm)
                    x0 = reg.vmula(x0, old3, c3, mask=fm)
                    x0 = reg.vmula(x0, old1, c1, mask=fm)
                    x0 = reg.vmula(x0, old2, c2, mask=fm)
                    x0 = reg.vmula(x0, fx, p, mask=fm)
                    hbf = reg.vcast(x0, dt.bfloat16, mask=fm, rounding=RoundingMode.RN)
                    reg.vstore_pack(h, j, hbf, fm, pack_mode=reg.PackMode.B32_TO_B16)
                    x = reg.vcast(hbf, dt.float32, mask=fm)
                else:
                    x = reg.vcast(reg.vload_unpack(h, j, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=fm)
                y = reg.vcast(reg.vload_unpack(key, j, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=fm)
                a = reg.vcast(reg.vload_unpack(wq, j, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=fm)
                b = reg.vcast(reg.vload_unpack(wk, j, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=fm)
                s0 = reg.vadd(s0, reg.vreduce_sum(reg.vmul(x, x, mask=fm), mask=fm), mask=fm)
                s1 = reg.vadd(s1, reg.vreduce_sum(reg.vmul(y, y, mask=fm), mask=fm), mask=fm)
                dot = reg.vmul(reg.vmul(x, reg.vmul(a, b, mask=fm), mask=fm), y, mask=fm)
                s2 = reg.vadd(s2, reg.vreduce_sum(dot, mask=fm), mask=fm)
            reg.vstore_first(slot, 0, s0)
            reg.vstore_first(slot, 1, s1)
            reg.vstore_first(slot, 2, s2)
            reg.vmem_bar(mode="vst_vld")
        vec_pipe_barrier(PIPE.ALL)
        slot[3] = slot[0] / dt.float32(5120.0)
        slot[4] = slot[1] / dt.float32(5120.0)
        vec_pipe_barrier(PIPE.ALL)
        with vf(mode="simd"):
            fm = reg.full_mask()
            one = reg.vdups(dt.float32(1.0), dtype=dt.float32)
            ed = reg.vdups(dt.float32(1.0e-6), dtype=dt.float32)
            rx = reg.vsqrt(reg.vadds(reg.vload_broadcast(slot, 3), eps, mask=fm), mask=fm)
            ry = reg.vsqrt(reg.vadds(reg.vload_broadcast(slot, 4), eps, mask=fm), mask=fm)
            inv = reg.vdiv(reg.vdiv(one, rx, mask=fm), ry, mask=fm)
            dot = reg.vmuls(reg.vmul(reg.vload_broadcast(slot, 2), inv, mask=fm), dt.float32(0.0139754247), mask=fm)
            mag = reg.vsqrt(reg.vmax(reg.vabs(dot, mask=fm), ed, mask=fm), mask=fm)
            neg = reg.vlts(reg.vreinterpret(dot, dt.int32), dt.int32(0), mask=fm)
            arg = reg.vselect(mag, reg.vmuls(mag, dt.float32(-1.0), mask=fm), cond_mask=neg)
            dem = reg.vadds(reg.vexp(arg, mask=fm), dt.float32(1.0), mask=fm)
            reg.vstore_first(slot, 5, dot)
            reg.vstore_first(slot, 6, mag)
            reg.vstore_first(slot, 7, dem)
            reg.vmem_bar(mode="vst_vld")
        vec_pipe_barrier(PIPE.ALL)
        slot[7] = dt.float32(1.0) / slot[7]
        vec_pipe_barrier(PIPE.ALL)

        if mask_gm[i] != 0:
            with vf(mode="simd"):
                fm = reg.full_mask()
                coeff = reg.vload_broadcast(slot, 7)
                for j in d.range(0, 5120, 64, unroll=4):
                    x = reg.vcast(reg.vload_unpack(h, j, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=fm)
                    y = reg.vcast(reg.vload_unpack(val, j, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=fm)
                    z = reg.vadd(x, reg.vmul(y, coeff, mask=fm), mask=fm)
                    o = reg.vcast(z, dt.bfloat16, mask=fm, rounding=RoundingMode.RN)
                    reg.vstore_pack(h, j, o, fm, pack_mode=reg.PackMode.B32_TO_B16)
                reg.vmem_bar(mode="vst_vld")
        mem_copy(from_tensor(result, dt.bfloat16, make_layout((5120,)), offset=gidx * 10240), h)
        vec_pipe_barrier(PIPE.MTE3)

    @kernel(schedmode=1)
    def _gate_hc_kernel(
        res_gm: Tensor,
        pre_gm: Tensor,
        fn_gm: Tensor,
        scale_gm: Tensor,
        base_gm: Tensor,
        gamma_gm: Tensor,
        scratch_gm: Tensor,
        new_pre_gm: Tensor,
        new_post_gm: Tensor,
        new_comb_gm: Tensor,
        y_bf16_gm: Tensor,
        y_fp8_gm: Tensor,
        y_sf_gm: Tensor,
        kv_gm: Tensor,
        q_gm: Tensor,
        k_gm: Tensor,
        mask_gm: Tensor,
        result_gm: Tensor,
        ff_gm: Tensor,
        post_gm: Tensor,
        comb_gm: Tensor,
        gate_eps: dt.float32,
        norm_eps: dt.float32,
        hc_eps: dt.float32,
    ):
        aiv = dt.int64(get_block_idx())
        saved = get_ctrl()
        set_ctrl(saved & ~FP4_CTRL_CLEAR_MASK)

        h_in_ub = Buffer(MemLoc.UB, dt.float32, make_layout((t_dim * W_COLS,)))
        gamma_ub = Buffer(MemLoc.UB, dt.bfloat16, make_layout((W_COLS,)))
        sc_ub = Buffer(MemLoc.UB, dt.float32, make_layout((8,)))
        bs_ub = Buffer(MemLoc.UB, dt.float32, make_layout((32,)))

        # One gate per (token, branch), one HC worker per 128 columns.
        # Each HC worker starts its projection load while gates are computed.
        pre_ub = Buffer(MemLoc.UB, dt.float32, make_layout((32,)))
        fn_ub = Buffer(MemLoc.UB, dt.float32, make_layout((R_FIXED * OUT_C, W_COLS)))
        if aiv < NUM_WORKERS:
            c_off = aiv * W_COLS
            mem_copy(pre_ub[0:24], from_tensor(pre_gm, dt.float32, make_layout((24,))))
            mem_copy(gamma_ub, gamma_gm[c_off : c_off + 128])
            src = from_tensor(
                fn_gm, dt.float32, make_layout((OUT_C * R_FIXED, W_COLS), stride=(H_FIXED, 1)), offset=c_off * 4
            )
            mem_copy(fn_ub, src, options=copy_options(l2_cache_ctl=CACHE_BYPASS))
        elif aiv < NUM_WORKERS + t_dim * R_FIXED:
            idx = aiv - NUM_WORKERS
            slot = Buffer(MemLoc.UB, dt.float32, make_layout((8,)))
            if d.const_expr(gate_workers < t_dim * R_FIXED):
                # Each gate owns a distinct output row. Drain both jobs before the shared fence.
                for job in d.range(idx, t_dim * R_FIXED, gate_workers):
                    _compute_gate(
                        job, res_gm, kv_gm, q_gm, k_gm, slot, gate_eps, ff_gm, post_gm, comb_gm, mask_gm, result_gm
                    )
            else:
                _compute_gate(
                    idx, res_gm, kv_gm, q_gm, k_gm, slot, gate_eps, ff_gm, post_gm, comb_gm, mask_gm, result_gm
                )
        syncg = BlockSync("all_vec_to_vec", flag_id=STANDALONE_HC_GATE_READY)
        syncg.arrive(PIPE.MTE3)
        syncg.wait(PIPE.MTE2)
        if aiv < NUM_WORKERS:
            c_off = aiv * W_COLS
            res_ub = Buffer(MemLoc.UB, dt.bfloat16, make_layout((24, 128)))
            mem_copy(res_ub, result_gm.reshape(24, H_FIXED)[0:24, c_off : c_off + 128])
            vec_pipe_barrier(PIPE.ALL)
            nr_f32 = Buffer(MemLoc.UB, dt.float32, make_layout((R_FIXED * t_dim * W_COLS,)))
            part_ub = Buffer(MemLoc.UB, dt.float32, make_layout((t_dim * PART_STRIDE,)))
            rms_out_ub = Buffer(MemLoc.UB, dt.float32, make_layout((8,)))
            res_f = res_ub.reshape(t_dim * R_FIXED * W_COLS)

            with vf(mode="simd"):
                fm = reg.full_mask()
                z0 = reg.vdups(dt.float32(0.0), dtype=dt.float32)
                reg.vstore(rms_out_ub, 0, z0, reg.create_mask("vl8", elem_bits=32))
                for t in d.range(t_dim):
                    t_x = t * W_COLS
                    t_r = t * R_FIXED * W_COLS
                    h_lo, h_hi, ss_hc = z0, z0, z0
                    for r in range(R_FIXED):
                        col_res = t_r + r * W_COLS
                        r_lo = reg.vcast(
                            reg.vload_unpack(res_f, col_res + 0, unpack_mode=reg.UnpackMode.B16_TO_B32),
                            dt.float32,
                            mask=fm,
                        )
                        r_hi = reg.vcast(
                            reg.vload_unpack(res_f, col_res + 64, unpack_mode=reg.UnpackMode.B16_TO_B32),
                            dt.float32,
                            mask=fm,
                        )
                        nr_off = (r * t_dim + t) * W_COLS
                        reg.vstore(nr_f32, nr_off + 0, r_lo, fm)
                        reg.vstore(nr_f32, nr_off + 64, r_hi, fm)
                        ss_hc = reg.vmula(reg.vmula(ss_hc, r_lo, r_lo, mask=fm), r_hi, r_hi, mask=fm)
                        pr = reg.vload_broadcast(pre_ub, t * 4 + r)
                        h_lo = reg.vmula(h_lo, r_lo, pr, mask=fm)
                        h_hi = reg.vmula(h_hi, r_hi, pr, mask=fm)
                    h_lo = reg.vcast(
                        reg.vcast(h_lo, dt.bfloat16, mask=fm, rounding=RoundingMode.RN), dt.float32, mask=fm
                    )
                    h_hi = reg.vcast(
                        reg.vcast(h_hi, dt.bfloat16, mask=fm, rounding=RoundingMode.RN), dt.float32, mask=fm
                    )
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
                from_tensor(scratch_gm, dt.float32, make_layout((8,)), offset=(RMS_OFF_FLOATS + aiv * 8) * 4),
                rms_out_ub,
            )
            vec_pipe_barrier(PIPE.ALL)
            fn_f = fn_ub.reshape(R_FIXED * OUT_C * W_COLS)

            with vf(mode="simd"):
                fm = reg.full_mask()
                for o in d.range(OUT_C, unroll=2):
                    fo0 = o * (R_FIXED * W_COLS)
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
                    a5 = a4
                    if d.const_expr(t_dim == 6):
                        a5 = reg.vmula(
                            reg.vmul(reg.vload(nr_f32, 5 * W_COLS), f0_lo, mask=fm),
                            reg.vload(nr_f32, 5 * W_COLS + 64),
                            f0_hi,
                            mask=fm,
                        )
                    for r in d.range(1, R_FIXED):
                        fo = (o * R_FIXED + r) * W_COLS
                        f_lo, f_hi = reg.vload(fn_f, fo), reg.vload(fn_f, fo + 64)
                        rb = r * t_dim * W_COLS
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
                        if d.const_expr(t_dim == 6):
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
                    if d.const_expr(t_dim == 6):
                        reg.vstore_first(part_ub, 5 * PART_STRIDE + o, reg.vreduce_sum(a5, mask=fm))
                reg.vmem_bar(mode="vst_vld")

            dst_hc = from_tensor(
                scratch_gm,
                dt.float32,
                make_layout((t_dim, PART_STRIDE), stride=(NUM_WORKERS * PART_STRIDE, 1)),
                offset=aiv * PART_STRIDE * 4,
            )
            mem_copy(dst_hc, part_ub.reshape(t_dim, PART_STRIDE))
        elif aiv < NUM_WORKERS + 3:
            mem_copy(sc_ub[0:3], scale_gm[0:3])
            mem_copy(bs_ub[0:OUT_C], base_gm[0:OUT_C])
            vec_pipe_barrier(PIPE.ALL)

        sync0 = BlockSync("all_vec_to_vec", flag_id=STANDALONE_HC_REDUCE_READY)
        sync0.arrive(PIPE.MTE3)
        sync0.wait(PIPE.MTE2)

        if aiv < NUM_WORKERS:
            c_off = aiv * W_COLS
            rms_all = Buffer(MemLoc.UB, dt.float32, make_layout((NUM_WORKERS * 8,)))
            mem_copy(
                rms_all, from_tensor(scratch_gm, dt.float32, make_layout((NUM_WORKERS * 8,)), offset=RMS_OFF_FLOATS * 4)
            )
            vec_pipe_barrier(PIPE.ALL)

            y_bf_ub = Buffer(MemLoc.UB, dt.bfloat16, make_layout((t_dim, W_COLS)))
            y_f32_ub = Buffer(MemLoc.UB, dt.float32, make_layout((t_dim * W_COLS,)))
            inv_rms_ub = Buffer(MemLoc.UB, dt.float32, make_layout((8,)))
            ybf_f = y_bf_ub.reshape(t_dim * W_COLS)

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
                for t in d.range(t_dim):
                    ir = reg.vload_broadcast(inv_rms_ub, t)
                    h_lo = reg.vmul(reg.vmul(reg.vload(h_in_ub, t * W_COLS + 0), ir, mask=fm), g_lo, mask=fm)
                    h_hi = reg.vmul(reg.vmul(reg.vload(h_in_ub, t * W_COLS + 64), ir, mask=fm), g_hi, mask=fm)
                    bf_lo = reg.vcast(h_lo, dt.bfloat16, mask=fm, rounding=RoundingMode.RN)
                    bf_hi = reg.vcast(h_hi, dt.bfloat16, mask=fm, rounding=RoundingMode.RN)
                    reg.vstore_pack(ybf_f, t * W_COLS + 0, bf_lo, fm, pack_mode=reg.PackMode.B32_TO_B16)
                    reg.vstore_pack(ybf_f, t * W_COLS + 64, bf_hi, fm, pack_mode=reg.PackMode.B32_TO_B16)
                    if d.const_expr(emit_qkv):
                        reg.vstore(y_f32_ub, t * W_COLS + 0, reg.vcast(bf_lo, dt.float32, mask=fm), fm)
                        reg.vstore(y_f32_ub, t * W_COLS + 64, reg.vcast(bf_hi, dt.float32, mask=fm), fm)
                reg.vmem_bar(mode="vst_vld")

            mem_copy(y_bf16_gm[0:t_dim, c_off : c_off + W_COLS], y_bf_ub)

            if d.const_expr(emit_qkv):
                q_ub = Buffer(MemLoc.UB, dt.float8_e4m3fn, make_layout((t_dim, W_COLS)))
                sf_ub = Buffer(MemLoc.UB, dt.uint8, make_layout((32,)))
                gsf_out = Buffer(MemLoc.UB, dt.int16, make_layout((2, GEMM_SF_UB_STRIDE)))
                _quant_dual_group(y_f32_ub, q_ub.reshape(t_dim * W_COLS), sf_ub, t_dim * 2)
                vec_pipe_barrier(PIPE.ALL)
                mem_copy(y_fp8_gm[0:t_dim, c_off : c_off + W_COLS], q_ub)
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
                vec_pipe_barrier(PIPE.ALL)
                target = from_tensor(y_sf_gm, dt.int16, make_layout((2, GEMM_SF_UB_STRIDE)), offset=aiv * 128)
                mem_copy(target, gsf_out)
            vec_pipe_barrier(PIPE.MTE3)
        elif aiv < NUM_WORKERS + 3:
            pair_id = aiv - NUM_WORKERS
            tok0 = pair_id * 2
            p_pair = Buffer(MemLoc.UB, dt.float32, make_layout((2 * NUM_WORKERS * PART_STRIDE,)))
            if d.const_expr(t_dim == 6):
                mem_copy(
                    p_pair,
                    from_tensor(
                        scratch_gm,
                        dt.float32,
                        make_layout((2 * NUM_WORKERS * PART_STRIDE,)),
                        offset=tok0 * NUM_WORKERS * PART_STRIDE * 4,
                    ),
                )
            else:
                if pair_id < 2:
                    mem_copy(
                        p_pair,
                        from_tensor(
                            scratch_gm,
                            dt.float32,
                            make_layout((2 * NUM_WORKERS * PART_STRIDE,)),
                            offset=tok0 * NUM_WORKERS * PART_STRIDE * 4,
                        ),
                    )
                else:
                    one_tok = NUM_WORKERS * PART_STRIDE
                    mem_copy(
                        p_pair[0:one_tok],
                        from_tensor(scratch_gm, dt.float32, make_layout((one_tok,)), offset=4 * one_tok * 4),
                    )
                    mem_copy(
                        p_pair[one_tok : 2 * one_tok],
                        from_tensor(scratch_gm, dt.float32, make_layout((one_tok,)), offset=4 * one_tok * 4),
                    )
            vec_pipe_barrier(PIPE.ALL)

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

            if d.const_expr(t_dim == 6):
                mem_copy(from_tensor(new_pre_gm, dt.float32, make_layout((8,)), offset=pair_id * 32), out_pre)
                mem_copy(from_tensor(new_post_gm, dt.float32, make_layout((8,)), offset=pair_id * 32), out_post)
                mem_copy(from_tensor(new_comb_gm, dt.float32, make_layout((32,)), offset=pair_id * 128), out_comb)
            else:
                if pair_id < 2:
                    mem_copy(from_tensor(new_pre_gm, dt.float32, make_layout((8,)), offset=pair_id * 32), out_pre)
                    mem_copy(from_tensor(new_post_gm, dt.float32, make_layout((8,)), offset=pair_id * 32), out_post)
                    mem_copy(from_tensor(new_comb_gm, dt.float32, make_layout((32,)), offset=pair_id * 128), out_comb)
                else:
                    mem_copy(from_tensor(new_pre_gm, dt.float32, make_layout((4,)), offset=4 * 16), out_pre[:4])
                    mem_copy(from_tensor(new_post_gm, dt.float32, make_layout((4,)), offset=4 * 16), out_post[:4])
                    mem_copy(from_tensor(new_comb_gm, dt.float32, make_layout((16,)), offset=4 * 64), out_comb[:16])
            vec_pipe_barrier(PIPE.MTE3)

        set_ctrl(saved)

    @host
    def launch(
        res_gm,
        pre_gm,
        fn_gm,
        scale_gm,
        base_gm,
        gamma_gm,
        scratch_gm,
        new_pre_gm,
        new_post_gm,
        new_comb_gm,
        y_bf16_gm,
        y_fp8_gm,
        y_sf_gm,
        kv_gm,
        q_gm,
        k_gm,
        mask_gm,
        result_gm,
        ff_gm,
        post_gm,
        comb_gm,
        gate_eps: dt.float32,
        norm_eps: dt.float32,
        hc_eps: dt.float32,
    ):
        _gate_hc_kernel[workers](
            res_gm,
            pre_gm,
            fn_gm,
            scale_gm,
            base_gm,
            gamma_gm,
            scratch_gm,
            new_pre_gm,
            new_post_gm,
            new_comb_gm,
            y_bf16_gm,
            y_fp8_gm,
            y_sf_gm,
            kv_gm,
            q_gm,
            k_gm,
            mask_gm,
            result_gm,
            ff_gm,
            post_gm,
            comb_gm,
            gate_eps,
            norm_eps,
            hc_eps,
        )

    sp = d.TensorSpec
    return d.compile(
        launch,
        sp((t_dim, R_FIXED, H_FIXED), dt.bfloat16),
        sp((t_dim, R_FIXED), dt.float32),
        sp((OUT_C, K_FIXED), dt.float32),
        sp((3,), dt.float32),
        sp((OUT_C,), dt.float32),
        sp((H_FIXED,), dt.bfloat16),
        sp((SCRATCH_FLOATS,), dt.float32),
        sp((t_dim, R_FIXED), dt.float32),
        sp((t_dim, R_FIXED), dt.float32),
        sp((t_dim, R_FIXED, R_FIXED), dt.float32),
        sp((t_dim, H_FIXED), dt.bfloat16),
        sp((t_dim, H_FIXED), dt.float8_e4m3fn),
        sp((GEMM_SF_BYTES,), dt.uint8),
        sp((t_dim, 5 * H_FIXED), dt.bfloat16),
        sp((R_FIXED, H_FIXED), dt.bfloat16),
        sp((R_FIXED, H_FIXED), dt.bfloat16),
        sp((t_dim,), dt.uint8),
        sp((6, 4, 5120), dt.bfloat16),
        sp((6, 5120), dt.bfloat16),
        sp((6, 4), dt.float32),
        sp((6, 4, 4), dt.float32),
        dt.float32,
        dt.float32,
        dt.float32,
    )


def run_gate_hc_tail_collapse(
    hidden: torch.Tensor,
    pre_mix: torch.Tensor,
    projection: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    gamma: torch.Tensor,
    scratch: torch.Tensor,
    pre: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    normalized: torch.Tensor,
    fp8: torch.Tensor,
    fp8_scale: torch.Tensor,
    kv: torch.Tensor,
    query_weight: torch.Tensor,
    key_weight: torch.Tensor,
    active_mask: torch.Tensor,
    out: torch.Tensor,
    x: torch.Tensor,
    additive: torch.Tensor,
    comb_in: torch.Tensor,
    gate_eps: float,
    norm_eps: float,
    hc_eps: float,
    *,
    with_post: bool,
) -> torch.Tensor:
    """Fuse six-row Engram gate and HC collapse using explicitly bound buffers."""
    compile_gate_hc(with_post, stream_grid(torch.npu.current_stream()))(
        hidden,
        pre_mix,
        projection,
        scale,
        base,
        gamma,
        scratch,
        pre,
        post,
        comb,
        normalized,
        fp8,
        fp8_scale,
        kv,
        query_weight,
        key_weight,
        active_mask.view(torch.uint8),
        out,
        x,
        additive,
        comb_in,
        gate_eps,
        norm_eps,
        hc_eps,
    )
    return out
