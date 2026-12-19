# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Gate kernels for unrotated BF16 Engram activations."""

import torch
import triton
import triton.language as tl

from .._internal.checks import check_device, check_tensor


@triton.jit
def _hc_post_tile(
    hidden,
    x_ptr,
    post,
    comb,
    token,
    branch,
    col,
    valid,
    hidden_stride_t,
    hidden_stride_h,
    DIM: tl.constexpr,
    HC: tl.constexpr,
):
    # Match the 950DT BF16 HcPost MicroAPI accumulation and rounding.
    residual = tl.load(hidden + token * hidden_stride_t + col, valid, 0).to(tl.float32)
    h = residual * tl.load(comb + token * HC * HC + branch)
    for index in tl.static_range(3):
        source = (index + 2) % 3 + 1
        residual = tl.load(hidden + token * hidden_stride_t + source * hidden_stride_h + col, valid, 0).to(tl.float32)
        coefficient = tl.load(comb + (token * HC + source) * HC + branch)
        h = tl.fma(residual, coefficient, h)
    x = tl.load(x_ptr + token * DIM + col, valid, 0).to(tl.float32)
    h = tl.fma(x, tl.load(post + token * HC + branch), h)
    return h.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _engram_gate_kernel(
    hidden,
    kv,
    q,
    k,
    mask,
    output,
    post_x,
    post,
    comb,
    hidden_stride_t,
    hidden_stride_h,
    kv_stride_t,
    q_stride_h,
    q_stride_d,
    k_stride_h,
    k_stride_d,
    mask_stride,
    EPS: tl.constexpr,
    DIM: tl.constexpr,
    HC: tl.constexpr,
    BLOCK: tl.constexpr,
    FUSE_POST: tl.constexpr,
):
    token = tl.program_id(0)
    branch = tl.program_id(1)
    col = tl.arange(0, BLOCK)
    valid = col < DIM
    if FUSE_POST:
        h = _hc_post_tile(
            hidden, post_x, post, comb, token, branch, col, valid, hidden_stride_t, hidden_stride_h, DIM, HC
        )
    else:
        h = tl.load(hidden + token * hidden_stride_t + branch * hidden_stride_h + col, valid, 0).to(tl.float32)
    key = tl.load(kv + token * kv_stride_t + branch * DIM + col, valid, 0).to(tl.float32)
    qw = tl.load(q + branch * q_stride_h + col * q_stride_d, valid, 0).to(tl.float32)
    kw = tl.load(k + branch * k_stride_h + col * k_stride_d, valid, 0).to(tl.float32)
    # Match the unfused FP32 operation order; do not contract the residual FMA.
    rstd = tl.rsqrt(tl.sum(h * h, 0) / DIM + EPS)
    rstd *= tl.rsqrt(tl.sum(key * key, 0) / DIM + EPS)
    dot = tl.sum((h * (qw * kw)) * key, 0) * rstd * (DIM**-0.5)
    magnitude = tl.sqrt(tl.maximum(tl.abs(dot), 1e-6))
    negative = (dot.to(tl.int32, bitcast=True) & -2147483648) != 0
    gate = tl.sigmoid(tl.where(negative, -magnitude, magnitude))
    active = tl.load(mask + token * mask_stride) != 0
    gate = tl.where(active, gate, 0.0)
    value = tl.load(kv + token * kv_stride_t + HC * DIM + col, valid, 0).to(tl.float32)
    tl.store(output + (token * HC + branch) * DIM + col, tl.where(active, h + gate * value, h), valid)


def fused_engram_gate(
    hidden: torch.Tensor,
    kv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    token_mask: torch.Tensor,
    eps: float,
    *,
    writeback: bool = False,
    hc_post: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Gate [T,H,D] residuals using [T,(H+1)*D] KV and [H,D] weights.

    HC post reads all four branches before rounding. It requires a disjoint
    destination. Ordinary writeback may alias each contiguous residual row.
    """
    tokens, branches, dim = hidden.shape
    check_device(hidden, kv, q_weight, k_weight, token_mask)
    if (
        kv.shape != (tokens, (branches + 1) * dim)
        or q_weight.shape != (branches, dim)
        or k_weight.shape != (branches, dim)
        or token_mask.numel() < tokens
        or token_mask.ndim != 1
    ):
        raise ValueError("Incompatible Engram gate operands")
    if hc_post is not None:
        check_device(hidden, *hc_post)
        if branches != 4:
            raise ValueError("HC post requires four branches")
        check_tensor(hc_post[0], (tokens, dim), torch.bfloat16)
        check_tensor(hc_post[1], (tokens, 4), torch.float32)
        check_tensor(hc_post[2], (tokens, 4, 4), torch.float32)
    if hidden.stride(-1) != 1 or kv.stride(-1) != 1:
        raise ValueError("fused Engram gate requires contiguous hidden/key channels")
    if writeback and (hc_post is not None or not hidden.is_contiguous()):
        raise ValueError("Engram gate writeback requires disjoint contiguous residual rows")
    output = hidden if writeback else torch.empty(hidden.shape, dtype=hidden.dtype, device=hidden.device)
    post_x, post, comb = hc_post if hc_post is not None else (None, None, None)
    if tokens:
        _engram_gate_kernel[(tokens, branches)](
            hidden,
            kv,
            q_weight,
            k_weight,
            token_mask,
            output,
            post_x,
            post,
            comb,
            hidden.stride(0),
            hidden.stride(1),
            kv.stride(0),
            *q_weight.stride(),
            *k_weight.stride(),
            token_mask.stride(0),
            EPS=eps,
            DIM=dim,
            HC=branches,
            BLOCK=triton.next_power_of_2(dim),
            FUSE_POST=hc_post is not None,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return output
