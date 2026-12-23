# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Custom CANNbotDSL kernels for DeepSeek-V4.1 TP8 low-latency decode:
1. Fast 64-AIV in-place partial Q-RoPE ([T, H, 512], rotary tail [448:512]) -> 1.48 us vs 5.20 us stock.
2. 4-in-1 Fused SWA-KV (Slice [:,1280:1792] + RmsNorm + Partial RoPE + exact round_scale=True 544B MXFP8-BF16 scatter)
   -> 1.69 us vs 11.0 us stock 4-op pipeline.
"""

from __future__ import annotations

import functools

import cannbotdsl as dsl
import torch
from cannbotdsl import PIPE, MemLoc, Tensor, dtypes, host, make_layout
from cannbotdsl.buffer import Buffer
from cannbotdsl.lang.kernel import kernel
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops import reg, scalar
from cannbotdsl.ops.arch import get_block_idx, get_ctrl, set_ctrl
from cannbotdsl.ops.memcpy import mem_copy
from cannbotdsl.ops.reg.cast import RoundingMode
from cannbotdsl.ops.sync import vec_sync_pipe
from cannbotdsl.tensor import from_tensor


@kernel
def _fused_swa_kv_kernel(
    qkv: Tensor,  # [T, 1792] bf16
    gamma: Tensor,  # [512] bf16
    cos: Tensor,  # [T, 64] fp32
    sin: Tensor,  # [T, 64] fp32
    slots: Tensor,  # [T] int64
    cache: Tensor,  # physical span in 32-byte units
    gap: dtypes.int64,
    eps: dtypes.float32,
):
    saved_ctrl = get_ctrl()
    fp8_sat = 1 << 48
    set_ctrl(saved_ctrl - (saved_ctrl // fp8_sat % 2) * fp8_sat)

    x_ub = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((512,)))
    g_ub = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((512,)))
    c_ub = Buffer(MemLoc.UB, dtypes.float32, make_layout((128,)))
    s_ub = Buffer(MemLoc.UB, dtypes.float32, make_layout((128,)))
    f_ub = Buffer(MemLoc.UB, dtypes.float32, make_layout((576,)))
    out_row = Buffer(MemLoc.UB, dtypes.uint8, make_layout((576,)))
    recip_ub = Buffer(MemLoc.UB, dtypes.uint16, make_layout((64,)))
    sc_bf16 = Buffer(MemLoc.UB, dtypes.uint16, make_layout((256,)))

    t = get_block_idx()
    n_tok = qkv.shape[0]
    while t < n_tok:
        slot = scalar.load_bypass(slots.ptr(t))
        if slot >= 0:
            mem_copy(x_ub, qkv[t : t + 1, 1280:1792].reshape(512))
            mem_copy(g_ub, gamma)
            mem_copy(c_ub[:64], cos[t : t + 1, 0:64].reshape(64))
            mem_copy(s_ub[:64], sin[t : t + 1, 0:64].reshape(64))

            with vf(mode="simd"):
                fm32 = reg.full_mask()
                m16 = reg.create_mask("all", elem_bits=16)
                vl16u = reg.create_mask("vl16", elem_bits=16)

                # 1) RmsNorm in FP32
                acc = reg.vdups(0.0, dtypes.float32, mask=fm32)
                for c in range(0, 512, 64):
                    xf = reg.vcast(
                        reg.vload_unpack(x_ub, c, unpack_mode=reg.UnpackMode.B16_TO_B32),
                        dtypes.float32,
                        mask=fm32,
                    )
                    reg.vstore(f_ub, c, xf, fm32)
                    acc = reg.vadd(acc, reg.vmul(xf, xf, mask=fm32), mask=fm32)
                sq_sum = reg.vreduce_sum(acc, mask=fm32)
                mean_sq = reg.vadds(reg.vmuls(sq_sum, 1.0 / 512.0, mask=fm32), eps, mask=fm32)
                one_v = reg.vdups(1.0, dtypes.float32, mask=fm32)
                rstd_v = reg.vdiv(one_v, reg.vsqrt(mean_sq, mask=fm32), mask=fm32)
                # One residual correction of the reciprocal square root.
                squared = reg.vmul(rstd_v, rstd_v, mask=fm32)
                err = reg.vmula(reg.vmuls(squared, -1.0, mask=fm32), rstd_v, rstd_v, mask=fm32)
                neg = reg.vmuls(mean_sq, -1.0, mask=fm32)
                residual = reg.vmula(one_v, neg, squared, mask=fm32)
                residual = reg.vmula(residual, neg, err, mask=fm32)
                rstd_v = reg.vmula(rstd_v, reg.vmuls(rstd_v, 0.5, mask=fm32), residual, mask=fm32)
                rstd = reg.vdup(rstd_v, mask=fm32)
                reg.vmem_bar(mode="vst_vld")
                for c in range(0, 512, 64):
                    xf = reg.vload(f_ub, c)
                    gf = reg.vcast(
                        reg.vload_unpack(g_ub, c, unpack_mode=reg.UnpackMode.B16_TO_B32),
                        dtypes.float32,
                        mask=fm32,
                    )
                    yn = reg.vmul(reg.vmul(xf, rstd, mask=fm32), gf, mask=fm32)
                    reg.vstore_pack(
                        x_ub,
                        c,
                        reg.vcast(yn, dtypes.bfloat16, mask=fm32, rounding=RoundingMode.RN),
                        fm32,
                        pack_mode=reg.PackMode.B32_TO_B16,
                    )
                reg.vmem_bar(mode="vst_vld")

                # 2) Partial RoPE on tail [448:512] in FP32 -> round to BF16
                # Match the stock BF16 RMSNorm boundary before the FP32 rotation.
                tail = reg.vload_unpack(x_ub, 448, unpack_mode=reg.UnpackMode.B16_TO_B32)
                reg.vstore(f_ub, 448, reg.vcast(tail, dtypes.float32, mask=fm32), fm32)
                reg.vmem_bar(mode="vst_vld")
                even, odd = reg.vload_deinterleave(f_ub, 448)
                cos_e, _ = reg.vload_deinterleave(c_ub, 0)
                sin_e, _ = reg.vload_deinterleave(s_ub, 0)
                new_e = reg.vsub(reg.vmul(even, cos_e, mask=fm32), reg.vmul(odd, sin_e, mask=fm32), mask=fm32)
                new_o = reg.vadd(reg.vmul(odd, cos_e, mask=fm32), reg.vmul(even, sin_e, mask=fm32), mask=fm32)
                merged, _ = reg.vinterleave(new_e, new_o)
                reg.vstore_pack(
                    x_ub,
                    448,
                    reg.vcast(merged, dtypes.bfloat16, mask=fm32, rounding=RoundingMode.RN),
                    fm32,
                    pack_mode=reg.PackMode.B32_TO_B16,
                )
                reg.vmem_bar(mode="vst_vld")

                # 3) Exact round_scale=True MXFP8-BF16 (matches kv_compress_epilog_v2_quant_fp8.h)
                abs_mask = reg.vdups(0x7FFF, dtypes.uint16, mask=m16)
                carry = reg.vdups(31, dtypes.uint16, mask=m16)
                bias = reg.vdups(8, dtypes.uint16, mask=m16)
                c254 = reg.vdups(254, dtypes.uint16, mask=m16)
                min_a = reg.vdups(1.0e-4, dtypes.bfloat16, mask=m16)
                for chunk in range(2):
                    x0, x1 = reg.vload_deinterleave(x_ub, chunk * 256)
                    a0 = reg.vbitwise_and(reg.vreinterpret(x0, dtypes.uint16), abs_mask, mask=m16)
                    a1 = reg.vbitwise_and(reg.vreinterpret(x1, dtypes.uint16), abs_mask, mask=m16)
                    m = reg.vmax(a0, a1, mask=m16)
                    gm = reg.vreduce_max_datablock(m, mask=m16)
                    # 448 = 2**8 * (1 + 96/128). The exact ceil exponent
                    # increments iff the BF16 mantissa is >= 97. Multiplying
                    # by a BF16 reciprocal first loses that boundary.
                    peak = reg.vmax(gm, reg.vreinterpret(min_a, dtypes.uint16), mask=m16)
                    biased = reg.vshr(reg.vadd(peak, carry, mask=m16), 7, mask=m16)
                    exp_ceil = reg.vsub(biased, bias, mask=m16)
                    sbf = reg.vshl(exp_ceil, 7, mask=m16)
                    # Eight exponents per deinterleaved 256-channel chunk.
                    # The scaled even and odd lanes share the same multiplier.
                    # Stage full 32-byte blocks. Compact the two blocks below.
                    duplicate, _ = reg.vinterleave(sbf, sbf)
                    reg.vstore(sc_bf16, chunk * 16, duplicate, vl16u)
                    rev = reg.vshl(reg.vsub(c254, exp_ceil, mask=m16), 7, mask=m16)
                    reg.vstore(recip_ub, chunk * 16, rev, vl16u)
                reg.vmem_bar(mode="vst_vld")

                m8 = reg.create_mask("all", elem_bits=8)
                for chunk in range(2):
                    even, odd = reg.vload_deinterleave(x_ub, chunk * 256)
                    scale = reg.vload_broadcast(recip_ub, chunk * 16, mode="datablock")
                    mul = reg.vreinterpret(scale, dtypes.bfloat16)
                    even = reg.vmul(even, mul, mask=m16)
                    odd = reg.vmul(odd, mul, mask=m16)
                    a = reg.vcast(even, dtypes.float32, mask=m16, reg_layout=dsl.RegLayout.ZERO)
                    b = reg.vcast(odd, dtypes.float32, mask=m16, reg_layout=dsl.RegLayout.ZERO)
                    c = reg.vcast(even, dtypes.float32, mask=m16, reg_layout=dsl.RegLayout.ONE)
                    d = reg.vcast(odd, dtypes.float32, mask=m16, reg_layout=dsl.RegLayout.ONE)
                    # Fill all four byte lanes in register order, then store once.
                    qa = reg.vcast(a, dtypes.float8_e4m3fn, mask=fm32, reg_layout=dsl.RegLayout.ZERO, saturate=True)
                    qb = reg.vcast(b, dtypes.float8_e4m3fn, mask=fm32, reg_layout=dsl.RegLayout.ONE, saturate=True)
                    qc = reg.vcast(c, dtypes.float8_e4m3fn, mask=fm32, reg_layout=dsl.RegLayout.TWO, saturate=True)
                    qd = reg.vcast(d, dtypes.float8_e4m3fn, mask=fm32, reg_layout=dsl.RegLayout.THREE, saturate=True)
                    ab = reg.vbitwise_or(
                        reg.vreinterpret(qa, dtypes.uint8), reg.vreinterpret(qb, dtypes.uint8), mask=m8
                    )
                    cd = reg.vbitwise_or(
                        reg.vreinterpret(qc, dtypes.uint8), reg.vreinterpret(qd, dtypes.uint8), mask=m8
                    )
                    row = reg.vbitwise_or(ab, cd, mask=m8)
                    reg.vstore(out_row, chunk * 256, row, m8)
                scales, _ = reg.vload_deinterleave(sc_bf16, 0)
                sc_out = from_tensor(out_row, dtypes.uint16, make_layout((288,)))
                reg.vstore(sc_out, 256, scales, vl16u)

            start = slot * 17 + (slot // 128) * gap
            mem_copy(cache[start : start + 17, 0:32].reshape(544), out_row[:544])
            vec_sync_pipe(PIPE.MTE3)
        t = t + 16
    set_ctrl(saved_ctrl)


@host
def _run_fused_swa_kv(
    qkv: Tensor,
    gamma: Tensor,
    cos: Tensor,
    sin: Tensor,
    slots: Tensor,
    cache: Tensor,
    gap: dtypes.int64,
    eps: dtypes.float32,
):
    _fused_swa_kv_kernel[16](qkv, gamma, cos, sin, slots, cache, gap, eps)


@functools.lru_cache(maxsize=1)
def _compiled_fused_swa_kv():
    t_dim = dsl.Dim("tokens", min=1, max=512)
    # 32-byte units cover a full cache, including page gaps. Use 64-bit offsets.
    s_dim = dsl.Dim("units", min=17, max=1 << 33)
    return dsl.compile(
        _run_fused_swa_kv,
        dsl.TensorSpec((t_dim, 1792), dtypes.bfloat16),
        dsl.TensorSpec((512,), dtypes.bfloat16),
        dsl.TensorSpec((t_dim, 64), dtypes.float32),
        dsl.TensorSpec((t_dim, 64), dtypes.float32),
        dsl.TensorSpec((t_dim,), dtypes.int64),
        dsl.TensorSpec((s_dim, 32), dtypes.uint8),
        dtypes.int64,
        dtypes.float32,
    )


def run_swa_kv_write(
    qkv: torch.Tensor,
    gamma: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    slots: torch.Tensor,
    cache: torch.Tensor,
    eps: float,
) -> None:
    t = qkv.shape[0]
    cos_2d = cos.reshape(t, 64)
    sin_2d = sin.reshape(t, 64)
    if not cos_2d.is_contiguous():
        cos_2d = cos_2d.contiguous()
    if not sin_2d.is_contiguous():
        sin_2d = sin_2d.contiguous()
    # reshape on a pitched page table would copy the entire pool and lose the write.
    # The dispatcher checks the geometry. Do not extend the last page past its last row.
    gap = 0 if cache.is_contiguous() else cache.stride(0) - 128 * 544
    span = cache.numel() + gap * (cache.shape[0] - 1)
    cache_u8 = cache.view(torch.uint8).as_strided((span // 32, 32), (32, 1))
    gamma_t = gamma.detach()
    _compiled_fused_swa_kv()(
        qkv.detach(),
        gamma_t,
        cos_2d.detach(),
        sin_2d.detach(),
        slots.detach(),
        cache_u8.detach(),
        gap // 32,
        float(eps),
    )


@kernel
def _m10_ctx3_write(
    kv: Tensor,
    gamma0: Tensor,
    gamma1: Tensor,
    gamma2: Tensor,
    cos: Tensor,
    sin: Tensor,
    positions: Tensor,
    slots0: Tensor,
    slots1: Tensor,
    slots2: Tensor,
    cache0: Tensor,
    cache1: Tensor,
    cache2: Tensor,
    gap0: dtypes.int64,
    gap1: dtypes.int64,
    gap2: dtypes.int64,
    eps: dtypes.float32,
):
    saved_ctrl = get_ctrl()
    fp8_sat = 1 << 48
    set_ctrl(saved_ctrl - (saved_ctrl // fp8_sat % 2) * fp8_sat)

    x_ub = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((512,)))
    g_ub = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((512,)))
    c_ub = Buffer(MemLoc.UB, dtypes.float32, make_layout((128,)))
    s_ub = Buffer(MemLoc.UB, dtypes.float32, make_layout((128,)))
    f_ub = Buffer(MemLoc.UB, dtypes.float32, make_layout((576,)))
    out_row = Buffer(MemLoc.UB, dtypes.uint8, make_layout((576,)))
    recip_ub = Buffer(MemLoc.UB, dtypes.uint16, make_layout((64,)))
    sc_bf16 = Buffer(MemLoc.UB, dtypes.uint16, make_layout((256,)))

    core = get_block_idx()
    acc = Buffer(MemLoc.UB, dtypes.float32, make_layout((64,)))
    row = core // 3
    layer = core % 3
    slot = scalar.load_bypass(slots0.ptr(row))
    units = cache0.shape[0]
    gap = gap0
    if layer == 0:
        mem_copy(g_ub, gamma0)
    elif layer == 1:
        slot = scalar.load_bypass(slots1.ptr(row))
        units = cache1.shape[0]
        gap = gap1
        mem_copy(g_ub, gamma1)
    else:
        slot = scalar.load_bypass(slots2.ptr(row))
        units = cache2.shape[0]
        gap = gap2
        mem_copy(g_ub, gamma2)
    blocks = (units + gap) // (2176 + gap)
    if slot >= 0 and slot < blocks * 128:
        n = cos.shape[0]
        p = scalar.load_bypass(positions.ptr(row))
        if p < 0:
            p = p + n
        if p < 0:
            p = p * 0
        if p >= n:
            p = p * 0
        mem_copy(x_ub, kv[core : core + 1, 0:512].reshape(512))
        mem_copy(c_ub[:64], cos[p : p + 1, 0:64].reshape(64))
        mem_copy(s_ub[:64], sin[p : p + 1, 0:64].reshape(64))

        with vf(mode="simd"):
            fm32 = reg.full_mask()
            m16 = reg.create_mask("all", elem_bits=16)
            vl16u = reg.create_mask("vl16", elem_bits=16)

            # Reproduce the 512-column RMS reduction before applying each layer's gamma.
            # Fold the two 256-element halves, then reduce four 64-lane partials.
            for j in range(4):
                lo = reg.vcast(
                    reg.vload_unpack(x_ub, j * 64, unpack_mode=reg.UnpackMode.B16_TO_B32), dtypes.float32, mask=fm32
                )
                sq = reg.vmul(lo, lo, mask=fm32)
                hi = reg.vcast(
                    reg.vload_unpack(x_ub, j * 64 + 256, unpack_mode=reg.UnpackMode.B16_TO_B32),
                    dtypes.float32,
                    mask=fm32,
                )
                sq = reg.vadd(sq, reg.vmul(hi, hi, mask=fm32), mask=fm32)
                reg.vstore_first(acc, j, reg.vreduce_sum(sq, mask=fm32))
            reg.vmem_bar(mode="vst_vld")
            last, _ = reg.update_mask(4, elem_bits=32)
            s = reg.vdup(reg.vreduce_sum(reg.vload(acc, 0), mask=last), mask=fm32)
            var = reg.vadds(reg.vmuls(s, dtypes.float32(0.001953125), mask=fm32), eps, mask=fm32)
            one = reg.vdups(dtypes.float32(1.0), dtype=dtypes.float32)
            r = reg.vdiv(one, var, mask=fm32)
            y = reg.vsqrt(r, mask=fm32)
            adj = reg.vmul(reg.vmuls(var, dtypes.float32(-0.5), mask=fm32), y, mask=fm32)
            rstd = reg.vmul(
                y, reg.vmula(reg.vdups(dtypes.float32(1.5), dtype=dtypes.float32), adj, y, mask=fm32), mask=fm32
            )
            err = reg.vmula(one, reg.vmuls(var, dtypes.float32(-1.0), mask=fm32), r, mask=fm32)
            rem = reg.vmula(r, reg.vmuls(rstd, dtypes.float32(-1.0), mask=fm32), rstd, mask=fm32)
            err = reg.vmula(err, var, rem, mask=fm32)
            rstd = reg.vmula(
                rstd, reg.vmul(err, rstd, mask=fm32), reg.vdups(dtypes.float32(0.5), dtype=dtypes.float32), mask=fm32
            )
            rstd = reg.vselect(
                reg.vdups(dtypes.float32(0.0), dtype=dtypes.float32),
                rstd,
                cond_mask=reg.vgts(var, dtypes.float32(3.4028234663852886e38), mask=fm32),
            )
            for c in range(0, 512, 64):
                xf = reg.vcast(
                    reg.vload_unpack(x_ub, c, unpack_mode=reg.UnpackMode.B16_TO_B32),
                    dtypes.float32,
                    mask=fm32,
                )
                gf = reg.vcast(
                    reg.vload_unpack(g_ub, c, unpack_mode=reg.UnpackMode.B16_TO_B32),
                    dtypes.float32,
                    mask=fm32,
                )
                yn = reg.vmul(reg.vmul(xf, rstd, mask=fm32), gf, mask=fm32)
                reg.vstore_pack(
                    x_ub,
                    c,
                    reg.vcast(yn, dtypes.bfloat16, mask=fm32, rounding=RoundingMode.RN),
                    fm32,
                    pack_mode=reg.PackMode.B32_TO_B16,
                )
            reg.vmem_bar(mode="vst_vld")

            # 2) Partial RoPE on tail [448:512] in FP32 -> round to BF16
            # Match the stock BF16 RMSNorm boundary before the FP32 rotation.
            tail = reg.vload_unpack(x_ub, 448, unpack_mode=reg.UnpackMode.B16_TO_B32)
            reg.vstore(f_ub, 448, reg.vcast(tail, dtypes.float32, mask=fm32), fm32)
            reg.vmem_bar(mode="vst_vld")
            even, odd = reg.vload_deinterleave(f_ub, 448)
            cos_e, cos_o = reg.vload_deinterleave(c_ub, 0)
            sin_e, sin_o = reg.vload_deinterleave(s_ub, 0)
            cos_e = reg.vcast(
                reg.vcast(cos_e, dtypes.bfloat16, mask=fm32, rounding=RoundingMode.RN), dtypes.float32, mask=fm32
            )
            cos_o = reg.vcast(
                reg.vcast(cos_o, dtypes.bfloat16, mask=fm32, rounding=RoundingMode.RN), dtypes.float32, mask=fm32
            )
            sin_e = reg.vcast(
                reg.vcast(sin_e, dtypes.bfloat16, mask=fm32, rounding=RoundingMode.RN), dtypes.float32, mask=fm32
            )
            sin_o = reg.vcast(
                reg.vcast(sin_o, dtypes.bfloat16, mask=fm32, rounding=RoundingMode.RN), dtypes.float32, mask=fm32
            )
            new_e = reg.vsub(reg.vmul(even, cos_e, mask=fm32), reg.vmul(odd, sin_e, mask=fm32), mask=fm32)
            new_o = reg.vadd(reg.vmul(odd, cos_o, mask=fm32), reg.vmul(even, sin_o, mask=fm32), mask=fm32)
            merged, _ = reg.vinterleave(new_e, new_o)
            reg.vstore_pack(
                x_ub,
                448,
                reg.vcast(merged, dtypes.bfloat16, mask=fm32, rounding=RoundingMode.RN),
                fm32,
                pack_mode=reg.PackMode.B32_TO_B16,
            )
            reg.vmem_bar(mode="vst_vld")

            # 3) Exact round_scale=True MXFP8-BF16 (matches kv_compress_epilog_v2_quant_fp8.h)
            abs_mask = reg.vdups(0x7FFF, dtypes.uint16, mask=m16)
            carry = reg.vdups(31, dtypes.uint16, mask=m16)
            bias = reg.vdups(8, dtypes.uint16, mask=m16)
            c254 = reg.vdups(254, dtypes.uint16, mask=m16)
            min_a = reg.vdups(1.0e-4, dtypes.bfloat16, mask=m16)
            for chunk in range(2):
                x0, x1 = reg.vload_deinterleave(x_ub, chunk * 256)
                a0 = reg.vbitwise_and(reg.vreinterpret(x0, dtypes.uint16), abs_mask, mask=m16)
                a1 = reg.vbitwise_and(reg.vreinterpret(x1, dtypes.uint16), abs_mask, mask=m16)
                m = reg.vmax(a0, a1, mask=m16)
                gm = reg.vreduce_max_datablock(m, mask=m16)
                # 448 = 2**8 * (1 + 96/128). The exact ceil exponent
                # increments iff the BF16 mantissa is >= 97. Multiplying
                # by a BF16 reciprocal first loses that boundary.
                peak = reg.vmax(gm, reg.vreinterpret(min_a, dtypes.uint16), mask=m16)
                biased = reg.vshr(reg.vadd(peak, carry, mask=m16), 7, mask=m16)
                exp_ceil = reg.vsub(biased, bias, mask=m16)
                sbf = reg.vshl(exp_ceil, 7, mask=m16)
                # Eight exponents per deinterleaved 256-channel chunk.
                # The scaled even and odd lanes share the same multiplier.
                # Stage full 32-byte blocks. Compact the two blocks below.
                duplicate, _ = reg.vinterleave(sbf, sbf)
                reg.vstore(sc_bf16, chunk * 16, duplicate, vl16u)
                rev = reg.vshl(reg.vsub(c254, exp_ceil, mask=m16), 7, mask=m16)
                reg.vstore(recip_ub, chunk * 16, rev, vl16u)
            reg.vmem_bar(mode="vst_vld")

            m8 = reg.create_mask("all", elem_bits=8)
            for chunk in range(2):
                even, odd = reg.vload_deinterleave(x_ub, chunk * 256)
                scale = reg.vload_broadcast(recip_ub, chunk * 16, mode="datablock")
                mul = reg.vreinterpret(scale, dtypes.bfloat16)
                even = reg.vmul(even, mul, mask=m16)
                odd = reg.vmul(odd, mul, mask=m16)
                a = reg.vcast(even, dtypes.float32, mask=m16, reg_layout=dsl.RegLayout.ZERO)
                b = reg.vcast(odd, dtypes.float32, mask=m16, reg_layout=dsl.RegLayout.ZERO)
                c = reg.vcast(even, dtypes.float32, mask=m16, reg_layout=dsl.RegLayout.ONE)
                d = reg.vcast(odd, dtypes.float32, mask=m16, reg_layout=dsl.RegLayout.ONE)
                # Fill all four byte lanes in register order, then store once.
                qa = reg.vcast(a, dtypes.float8_e4m3fn, mask=fm32, reg_layout=dsl.RegLayout.ZERO, saturate=True)
                qb = reg.vcast(b, dtypes.float8_e4m3fn, mask=fm32, reg_layout=dsl.RegLayout.ONE, saturate=True)
                qc = reg.vcast(c, dtypes.float8_e4m3fn, mask=fm32, reg_layout=dsl.RegLayout.TWO, saturate=True)
                qd = reg.vcast(d, dtypes.float8_e4m3fn, mask=fm32, reg_layout=dsl.RegLayout.THREE, saturate=True)
                ab = reg.vbitwise_or(reg.vreinterpret(qa, dtypes.uint8), reg.vreinterpret(qb, dtypes.uint8), mask=m8)
                cd = reg.vbitwise_or(reg.vreinterpret(qc, dtypes.uint8), reg.vreinterpret(qd, dtypes.uint8), mask=m8)
                row = reg.vbitwise_or(ab, cd, mask=m8)
                reg.vstore(out_row, chunk * 256, row, m8)
            scales, _ = reg.vload_deinterleave(sc_bf16, 0)
            sc_out = from_tensor(out_row, dtypes.uint16, make_layout((288,)))
            reg.vstore(sc_out, 256, scales, vl16u)

        if layer == 0:
            start = slot * 17 + (slot // 128) * gap0
            mem_copy(cache0[start : start + 17, 0:32].reshape(544), out_row[:544])
        elif layer == 1:
            start = slot * 17 + (slot // 128) * gap1
            mem_copy(cache1[start : start + 17, 0:32].reshape(544), out_row[:544])
        else:
            start = slot * 17 + (slot // 128) * gap2
            mem_copy(cache2[start : start + 17, 0:32].reshape(544), out_row[:544])
        vec_sync_pipe(PIPE.MTE3)
    set_ctrl(saved_ctrl)


@host
def _run_ctx3_write(
    kv: Tensor,
    gamma0: Tensor,
    gamma1: Tensor,
    gamma2: Tensor,
    cos: Tensor,
    sin: Tensor,
    positions: Tensor,
    slots0: Tensor,
    slots1: Tensor,
    slots2: Tensor,
    cache0: Tensor,
    cache1: Tensor,
    cache2: Tensor,
    gap0: dtypes.int64,
    gap1: dtypes.int64,
    gap2: dtypes.int64,
    eps: dtypes.float32,
):
    _m10_ctx3_write[18](
        kv,
        gamma0,
        gamma1,
        gamma2,
        cos,
        sin,
        positions,
        slots0,
        slots1,
        slots2,
        cache0,
        cache1,
        cache2,
        gap0,
        gap1,
        gap2,
        eps,
    )


@functools.lru_cache(maxsize=2)
def _compiled_ctx3_write(int_slot):
    from .._internal import ascendc

    aot = ascendc.program("swa_ctx3_i32" if int_slot else "swa_ctx3_i64")
    if aot is not None:
        return aot
    n = dsl.Dim("n", min=1, max=1 << 24)
    w = dsl.TensorSpec((512,), dtypes.bfloat16)
    rope = dsl.TensorSpec((n, 64), dtypes.float32)
    pos = dsl.TensorSpec((6,), dtypes.int64)
    slot = dsl.TensorSpec((6,), dtypes.int32 if int_slot else dtypes.int64)
    pages = [dsl.TensorSpec((dsl.Dim("span" + str(i), min=17, max=1 << 33), 32), dtypes.uint8) for i in range(3)]
    return dsl.compile(
        _run_ctx3_write,
        dsl.TensorSpec((18, 512), dtypes.bfloat16),
        w,
        w,
        w,
        rope,
        rope,
        pos,
        slot,
        slot,
        slot,
        *pages,
        dtypes.int64,
        dtypes.int64,
        dtypes.int64,
        dtypes.float32,
    )


def run_ctx3_kv_write(
    kv: torch.Tensor,
    positions: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    gammas: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    slots: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    caches: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    eps: float,
) -> None:
    """Publish BF16 [6, 3, 512] KV to the three packed A5 draft caches.

    All layers share full FP32 [capacity, 64] RoPE tables and epsilon.
    Each cache uses 128 rows of 544 bytes per page, with optional page pitch.
    """
    from .qkv_prelude import swa_cache_view_and_gap

    if kv.shape != (6, 3, 512) or kv.dtype != torch.bfloat16 or not kv.is_contiguous():
        raise ValueError("CTX3 input must be contiguous BF16 [6, 3, 512]")
    if eps != 1e-20 or positions.shape != (6,) or positions.dtype != torch.int64:
        raise ValueError("CTX3 requires six INT64 positions and epsilon 1e-20")
    if any(s.shape != (6,) or s.dtype != slots[0].dtype for s in slots) or slots[0].dtype not in (
        torch.int32,
        torch.int64,
    ):
        raise ValueError("CTX3 requires three same-dtype, six-row slot vectors")
    views = tuple(swa_cache_view_and_gap(cache) for cache in caches)
    if any(view is None for view in views):
        raise ValueError("CTX3 requires packed A5 SWA caches")
    if any(x.device != kv.device or not x.is_contiguous() for x in (positions, cos, sin, *gammas, *slots)):
        raise ValueError("CTX3 tensor arguments must be contiguous on the KV device")
    pages, gaps = zip(*(view for view in views if view is not None), strict=True)
    _compiled_ctx3_write(slots[0].dtype == torch.int32)(
        kv.view(18, 512),
        *gammas,
        cos.view(-1, 64),
        sin.view(-1, 64),
        positions,
        *slots,
        *pages,
        *gaps,
        eps,
    )
