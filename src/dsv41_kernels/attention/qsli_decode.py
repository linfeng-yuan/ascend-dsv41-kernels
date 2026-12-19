# SPDX-License-Identifier: Apache-2.0
"""V4.1 single-request QSLI schedule for a six-row decode graph.

The packaged A5 QSLI consumes 128 records of eight INT32s. Slots 0..35
are LI tile ranges, slots 36 onward hold LD merges of split TopK rows.
Only the existing C1 producer/consumer capture may share this schedule.
"""

import torch
import triton
import triton.language as tl


def can_decode_qsli(q, common, candidates, counts, positions, out, lengths, *, cube_cores: int = 32) -> bool:
    """Check whether the six-row C1 tensors can use the native QSLI plan."""
    cu, used = common["cu_seqlens_q"], common["seqused_k"]
    return (
        q.shape == (6, 32, 64)
        and q.dtype == torch.uint8
        and candidates is not None
        and counts is not None
        and candidates.shape == (6, 1, 2048)
        and counts.shape == (6, 1)
        and counts.dtype == torch.int32
        and counts.is_contiguous()
        and cu.shape == (2,)
        and cu.is_contiguous()
        and used.numel() == 1
        and cu.dtype == used.dtype == torch.int32
        and positions.shape == (6,)
        and positions.is_contiguous()
        and out is not None
        and out.shape == (6, 512)
        and out.is_contiguous()
        and lengths is not None
        and lengths.shape == (6, 1)
        and lengths.is_contiguous()
        and out.dtype == lengths.dtype == torch.int32
        and out.device == lengths.device == q.device
        and 30 <= cube_cores <= 36
    )


@triton.jit
def _qsli_plan(out, lengths, cu, seq_lens, program):
    # All six merge descriptors occupy one program (words 288..335).
    i = program * 128 + tl.arange(0, 128)
    rec = i // 8
    field = i % 8
    n = tl.load(cu + 1)
    used = tl.load(seq_lens)
    # Each query owns five worker slots, with one 512-token tile per 64 blocks.
    li = rec < 30
    ld = (rec >= 36) & (rec < 42)
    part = rec % 5
    row = tl.where(li, rec // 5, tl.where(ld, rec - 36, 0))
    tiles = (tl.load(lengths + row) + 63) // 64
    tiles = tl.where((row < n) & (used - n + row >= 0), tiles, 0)
    parts = tl.minimum(5, tl.maximum(1, tiles))
    start = part * tiles // parts
    end = (part + 1) * tiles // parts
    # Only one row per worker. The final range ends at the next row boundary.
    tail = (part + 1) == parts
    item = tl.where(field == 0, 1, 0)
    item = tl.where(field == 2, row, item)
    item = tl.where(field == 3, start, item)
    item = tl.where(field == 5, row + tail.to(tl.int32), item)
    item = tl.where((field == 6) & (~tail), end, item)
    item = tl.where(field == 7, rec, item)
    value = tl.where(li & (row < n) & (part < parts), item, 0)
    # The merge flag is the first LD record, so publish a split row there
    # even when the first query spans only one tile (e.g. lengths 512..517).
    first = tl.max(tl.where(ld & (parts > 1), row, 0), axis=0)
    swap = tl.where(row == 0, first, tl.where(row == first, 0, row))
    mparts = tl.minimum(5, (tl.load(lengths + swap) + 63) // 64)
    item = tl.where((field == 0) | (field == 6), 1, 0)
    item = tl.where(field == 2, swap, item)
    item = tl.where(field == 3, swap * 5, item)
    item = tl.where(field == 4, mparts, item)
    active = ld & (swap < n) & (used - n + swap >= 0) & (mparts > 1)
    tl.store(out + i, tl.where(active, item, value))


@triton.jit
def _dispatch(out, lengths, cu, seq_lens):
    # This decision is made on device on *every* replay. A zero schedule
    # leaves QSLI idle and _finish_qsli synthesizes the whole visible prefix.
    if tl.load(seq_lens) <= 512:
        i = tl.program_id(0) * 128 + tl.arange(0, 128)
        tl.store(out + i, tl.full((128,), 0, tl.int32))
    else:
        _qsli_plan(out, lengths, cu, seq_lens, tl.program_id(0))


@triton.jit
def _publish_qsli_plan(selected, pos, counts, cu, seq_lens, out, lengths, plan):
    # The QLI result and its candidate counts are ready on this stream.
    # Disjoint programs publish sorted positions and next-layer metadata.
    pid = tl.program_id(0)
    if pid < 6:
        _finish_qsli(selected, pos, cu, seq_lens, out, lengths, 1)
    else:
        worker = pid - 6
        used = tl.load(seq_lens)
        if used <= 2048:
            # Through four tiles a single LI worker owns each live row.
            # No LD merge. The zero schedule below 513 uses prefix synthesis.
            off = worker * 128 + tl.arange(0, 128)
            rec = off // 8
            field = off % 8
            row = rec // 5
            live = tl.load(cu + 1)
            active = (used > 512) & (rec < 30) & (rec % 5 == 0) & (row < live)
            word = tl.where(field == 0, 1, 0)
            word = tl.where(field == 2, row, word)
            word = tl.where(field == 5, row + 1, word)
            word = tl.where(field == 7, rec, word)
            tl.store(plan + off, tl.where(active, word, 0))
        else:
            _qsli_plan(plan, counts, cu, seq_lens, worker)


def publish_qsli(selected, pos, counts, cu, seq_lens, out, lengths):
    plan = torch.empty(1024, dtype=torch.int32, device=selected.device)
    _publish_qsli_plan[(14,)](selected, pos, counts, cu, seq_lens, out, lengths, plan)
    return plan


def build_qsli_plan(
    lengths: torch.Tensor,
    cu: torch.Tensor,
    seq_lens: torch.Tensor,
) -> torch.Tensor:
    """Build the private INT32 schedule from six candidate lengths and one request."""
    out = torch.empty(1024, dtype=torch.int32, device=lengths.device)
    _dispatch[(8,)](out, lengths, cu, seq_lens)
    return out


@triton.jit
def _finish_qsli(selected, pos, cu, seq_lens, out, lengths, RATIO: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, 512)
    idx = row * 512 + col
    limit = (tl.load(pos + row) + 1).to(tl.int32)
    if RATIO == 2:
        limit = limit // 2
    used = tl.load(seq_lens)
    n = tl.load(cu + 1)
    if used <= 512:
        # The producer exposes every visible 8-token block while it fits
        # in the candidate pool. A complete TopK has no score-dependent IDs.
        if RATIO == 2:
            # C2 positions count original tokens. Only completed pairs are cached.
            count = tl.where(row < n, tl.maximum(0, tl.minimum(limit, used)), 0)
        else:
            count = tl.where(row < n, tl.maximum(0, tl.minimum(limit, used - n + row + 1)), 0)
        tl.store(out + idx, tl.where(col < count, col, -1))
        tl.store(lengths + row, count)
    else:
        x = tl.load(selected + idx)
        valid = (row < n) & (x >= 0) & (x < limit)
        # Sort positive normal FP32 keys by reinterpreting the token IDs.
        bits = tl.where(valid, x + 0x00800000, 0x7F7FFFFF)
        keys = tl.extra.cann.extension.sort(bits.to(tl.float32, bitcast=True), dim=0, descending=False)
        bits = keys.to(tl.int32, bitcast=True)
        tl.store(out + idx, tl.where(bits == 0x7F7FFFFF, -1, bits - 0x00800000))
        tl.store(lengths + row, tl.sum(valid.to(tl.int32), axis=0))


def finish_qsli(selected, positions, cu, seq_lens, out, lengths, ratio=1):
    _finish_qsli[(6,)](selected, positions, cu, seq_lens, out, lengths, ratio)
    return out


run_qsli_decode = build_qsli_plan
