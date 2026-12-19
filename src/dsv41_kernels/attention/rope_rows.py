# SPDX-License-Identifier: Apache-2.0
"""Gather two registered RoPE pairs into their existing graph buffers."""

import torch
import triton
import triton.language as tl


@triton.jit
def _gather_rope_rows(pos, c0, s0, c1, s1, oc0, os0, oc1, os1, N: tl.constexpr):
    row = tl.program_id(0)
    p = tl.load(pos + row)
    # Only valid absolute token positions enter the cached gather path.
    valid = (p >= 0) & (p < N)
    offset = tl.arange(0, 64)
    src = tl.where(valid, p, 0).to(tl.int32) * 64 + offset
    dst = row * 64 + offset
    tl.store(oc0 + dst, tl.load(c0 + src))
    tl.store(os0 + dst, tl.load(s0 + src))
    tl.store(oc1 + dst, tl.load(c1 + src))
    tl.store(os1 + dst, tl.load(s1 + src))


def gather_rope_rows(positions: torch.Tensor, pairs: tuple) -> bool:
    """Gather two FP32 RoPE table pairs into preallocated [T, 64] views."""
    if len(pairs) != 2 or not positions.is_contiguous():
        return False
    (c0, s0, out0), (c1, s1, out1) = pairs
    sources = (c0, s0, c1, s1)
    outputs = (*out0, *out1)
    capacity = c0.shape[0]
    t = positions.shape[0]
    if not 0 < capacity <= 1048576:
        return False
    if any(x.shape != (capacity, 1, 1, 64) for x in sources):
        return False
    if any(x.shape != (t, 1, 1, 64) for x in outputs):
        return False
    if any(
        x.device != positions.device or x.dtype != torch.float32 or not x.is_contiguous() for x in (*sources, *outputs)
    ):
        return False
    _gather_rope_rows[(t,)](positions, *sources, *outputs, N=capacity)
    return True
