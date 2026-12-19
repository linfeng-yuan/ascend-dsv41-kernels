# SPDX-License-Identifier: Apache-2.0
"""Fused slot coordinates, RoPE rows, and DSpark SWA visibility."""

import torch
import triton
import triton.language as tl


@triton.jit
def _draft_swa_inputs5(
    slots,
    cu,
    pos,
    seq,
    coords,
    flat,
    idx,
    lengths,
    c0,
    s0,
    c1,
    s1,
    oc0,
    os0,
    oc1,
    os1,
    PAGE: tl.constexpr,
    N: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid == 0:
        tok = tl.arange(0, 8)
        slot = tl.load(slots + tok, tok < 5, other=-1).to(tl.int64)
        end = tl.load(cu + 1)
        valid = (tok < end) & (slot >= 0)
        physical = tl.maximum(slot, 0)
        tl.store(flat + tok, tl.where(valid, slot, -1), tok < 5)
        tl.store(coords + tok * 2, tl.where(valid, physical // PAGE, -1), tok < 5)
        tl.store(coords + tok * 2 + 1, tl.where(valid, physical % PAGE, -1), tok < 5)
    elif pid <= 5:
        row = pid - 1
        p = tl.load(pos + row)
        off = tl.arange(0, 64)
        src = tl.where((p >= 0) & (p < N), p, 0).to(tl.int32) * 64 + off
        dst = row * 64 + off
        tl.store(oc0 + dst, tl.load(c0 + src))
        tl.store(os0 + dst, tl.load(s0 + src))
        tl.store(oc1 + dst, tl.load(c1 + src))
        tl.store(os1 + dst, tl.load(s1 + src))
    else:
        # One request, five query rows. Preserve the invalid suffix even if
        # the previous graph replay wrote a longer window into this buffer.
        row = pid - 6
        end = tl.load(cu + 1)
        query_len = end - tl.load(cu)
        seq_len = tl.load(seq)
        start = tl.maximum(seq_len - query_len - 128, 0)
        count = tl.where(row < end, seq_len - start, 0)
        col = tl.arange(0, 256)
        tl.store(idx + row * 256 + col, tl.where(col < count, start + col, -1))
        tl.store(lengths + row, count)


def run_draft_swa_inputs5(
    slots: torch.Tensor,
    cu: torch.Tensor,
    positions: torch.Tensor,
    seq_lens: torch.Tensor,
    coordinates: torch.Tensor,
    flat_slots: torch.Tensor,
    indices: torch.Tensor,
    lengths: torch.Tensor,
    cos0: torch.Tensor,
    sin0: torch.Tensor,
    cos1: torch.Tensor,
    sin1: torch.Tensor,
    out_cos0: torch.Tensor,
    out_sin0: torch.Tensor,
    out_cos1: torch.Tensor,
    out_sin1: torch.Tensor,
    *,
    page_size: int,
) -> None:
    """Publish five rows of device metadata in one launch.

    Slots and positions are contiguous five-row vectors, CU is INT32 with
    two entries, and SWA output has 256 index slots per row. RoPE tables
    contain 64 FP32 elements per position, and outputs are [5, 64].
    """
    if page_size <= 0 or slots.shape != (5,) or positions.shape != (5,):
        raise ValueError("DSpark SWA input publication requires five rows and a positive page size")
    if cos0.ndim != 2 or cos0.shape[1] != 64 or not (cos0.shape == sin0.shape == cos1.shape == sin1.shape):
        raise ValueError("The two RoPE pairs must share the [positions, 64] layout")
    _draft_swa_inputs5[(11,)](
        slots,
        cu,
        positions,
        seq_lens,
        coordinates,
        flat_slots,
        indices,
        lengths,
        cos0,
        sin0,
        cos1,
        sin1,
        out_cos0,
        out_sin0,
        out_cos1,
        out_sin1,
        PAGE=page_size,
        N=cos0.shape[0],
    )
