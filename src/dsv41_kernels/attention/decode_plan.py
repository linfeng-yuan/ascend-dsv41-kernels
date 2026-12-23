# SPDX-License-Identifier: Apache-2.0
"""B=1, T<=6 QLI and MLA plans, including the 28-Cube FA schedule."""

from collections.abc import Callable
from functools import cache

import torch
import triton
import triton.language as tl

_LIMIT = 32768

# At each tile boundary the last partial query group can split once more.
# These are inclusive starts in original token coordinates, indexed by live Q.
# Both sets were checked at every length 0..32768 against the native planner.
_C1 = ((), (1,), (1,), (1, 2), (1, 3), (1, 2, 4), (1,))
_C2 = ((), (2,), (2,), (2,), (2,), (2, 3), (2, 4))


def representatives(ratio):
    width, offsets = (256, _C1) if ratio == 1 else (128, _C2)
    for live, starts in enumerate(offsets):
        yield live, 0
        for tile in range(0, _LIMIT, width):
            # Switching the candidate policy at 2048 * 8 precedes the
            # next tile's first token. Do not round this edge up.
            if ratio == 1 and live and tile == 16384:
                yield live, tile
            for offset in starts:
                yield live, tile + offset


@cache
def build_qli_table(
    device: torch.device,
    ratio: int,
    metadata_builder: Callable[..., torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build the device ABI lookup table outside graph capture."""

    # Only populated before graph capture. Keep the device's own full ABI,
    # including reserved words, without exporting binary plans between hosts.
    keys = list(representatives(ratio))
    starts = torch.tensor([q * (_LIMIT + 1) + n for q, n in keys], dtype=torch.int32, device="cpu")
    index = (
        torch.searchsorted(
            starts, torch.arange(7 * (_LIMIT + 1), dtype=torch.int32, device="cpu"), right=True, out_int32=True
        )
        - 1
    )
    args = [[0, q, n // ratio, n % ratio] for q, n in keys]
    inputs = torch.tensor(args, dtype=torch.int32, device=device)
    plans = []
    for row in inputs.unbind():
        plans.append(
            metadata_builder(
                cu_seqlens_q=row[:2],
                seqused_k=row[2:3],
                cmp_residual_k=row[3:] if ratio == 2 else None,
                batch_size=1,
                max_seqlen_q=-1,
                max_seqlen_k=-1,
                num_heads_q=32,
                num_heads_k=1,
                head_dim=128,
                topk=512,
                mask_mode=3,
                cmp_ratio=ratio,
                layout_q="TND",
                layout_k="PA_BBND",
                candidate_topk_blocks=2048 if ratio == 1 else -1,
                candidate_block_size=8 if ratio == 1 else -1,
            )
        )
    return index.to(device), torch.stack(plans)


@triton.jit
def _write_qli_decode_plan(out, index, plans, cu, lens, residual, LIMIT: tl.constexpr, full):
    live = tl.load(cu + 1)
    n = tl.load(lens)
    if residual is not None:
        n = 2 * n + tl.load(residual)
    valid = (live >= 0) & (live <= 6) & (n >= 0) & (n <= LIMIT)
    live = tl.where(valid, live, 0)
    n = tl.where(valid, n, 0)
    key = tl.load(index + live * (LIMIT + 1) + n)
    off = tl.arange(0, 1024)
    words = tl.load(plans + key * 1024 + off)
    tl.store(out + off, words)
    if full is not None:
        # Keep the canonical CANN schedule intact for all other consumers.
        # Inclusive K lengths already account for compressed C2 pairs.
        covered = tl.load(lens) <= 512
        if residual is None:
            # The native C1 producer preserves its private scratch in padded
            # rows. Replay its original schedule in every partial batch.
            covered = covered & (live == 6)
        tl.store(full + off, tl.where(covered, 0, words))


@triton.jit
def _qli_decode_plan(out, index, plans, cu, lens, residual, LIMIT: tl.constexpr, full):
    _write_qli_decode_plan(out, index, plans, cu, lens, residual, LIMIT, full)


@triton.jit
def _paired_qli_decode_plan(
    out1,
    index1,
    plans1,
    cu1,
    lens1,
    out2,
    index2,
    plans2,
    cu2,
    lens2,
    residual2,
    LIMIT: tl.constexpr,
    full1,
    full2,
):
    if tl.program_id(0) == 0:
        _write_qli_decode_plan(out1, index1, plans1, cu1, lens1, None, LIMIT, full1)
    else:
        _write_qli_decode_plan(out2, index2, plans2, cu2, lens2, residual2, LIMIT, full2)


def copy_qli_plan(out, table, cu, lens, residual, full=None):
    """Copy the live QLI plan into caller-owned output and optional full-graph buffers."""
    _qli_decode_plan[(1,)](out, *table, cu, lens, residual, LIMIT=_LIMIT, full=full)


def copy_qli_plan_pair(c1, c2):
    """Copy C1 and C2 in one launch using two `copy_qli_plan` argument tuples."""
    out1, table1, cu1, lens1, _, full1 = c1 if len(c1) == 6 else (*c1, None)
    out2, table2, cu2, lens2, residual2, full2 = c2 if len(c2) == 6 else (*c2, None)
    _paired_qli_decode_plan[(2,)](
        out1,
        *table1,
        cu1,
        lens1,
        out2,
        *table2,
        cu2,
        lens2,
        residual2,
        LIMIT=_LIMIT,
        full1=full1,
        full2=full2,
    )


@cache
def build_draft_table(
    device: torch.device,
    metadata_builder: Callable[..., torch.Tensor],
) -> torch.Tensor:
    """Build six SWA plans for DSpark row counts zero through five."""

    # One FA partition per row for 0..133 visible entries. The row's
    # request-relative offset still depends on the live prefix.
    lengths = torch.full((5, 1), 133, dtype=torch.int32, device=device)
    empty = torch.zeros_like(lengths)
    cu = torch.tensor([[0, i] for i in range(6)], dtype=torch.int32, device=device)
    return torch.stack(
        [
            metadata_builder(
                lengths,
                empty,
                cu_seqlens_q=offsets,
                num_heads_q=8,
                num_heads_kv=1,
                head_dim=512,
                quant_mode=1,
                layout_q="TND",
                layout_kv="PA_BBND",
                has_ori_kv=True,
                has_cmp_kv=False,
            )
            for offsets in cu.unbind()
        ]
    )


@triton.jit
def _draft_swa_plan(out, plans, cu):
    row = tl.minimum(5, tl.maximum(0, tl.load(cu + 1)))
    off = tl.arange(0, 1024)
    tl.store(out + off, tl.load(plans + row * 1024 + off))


def copy_draft_plan(out: torch.Tensor, table: torch.Tensor, cu: torch.Tensor) -> None:
    """Copy the live DSpark SWA plan from `build_draft_table` into `out`."""
    _draft_swa_plan[(1,)](out, table, cu)


@triton.jit
def _write_decode_plan(
    out,
    positions,
    lengths,
    seq_lens,
    query_start,
    RATIO: tl.constexpr,
    worker,
    PACKED: tl.constexpr,
):
    # Fixed N8 ABI. FA[36][9], FD[72][8], count at 900, reserved words zero.
    i = worker * 256 + tl.arange(0, 256)
    core = i // 9
    col = i % 9
    if PACKED:
        # Physical 4 and 13 start at logical slots 5 and 15. When the
        # previous row has a fifth tile they also emit slots 4 and 14.
        logical = core + (core >= 4).to(tl.int32) + (core >= 13).to(tl.int32)
        fa = core < 28
    else:
        logical = core
        fa = core < 30
    fd = (i >= 324) & (i < 420)
    fd_col = (i - 324) % 16
    row = tl.where(fa, logical // 5, tl.where(fd, (i - 324) // 16, 0))
    part = logical % 5
    if RATIO > 0:
        # The program containing word 900 independently evaluates all six
        # split flags. No cross-program reduction or atomic reset is needed.
        counter = (i >= 896) & (i < 902)
        row = tl.where(counter, i - 896, row)
        pos = tl.load(positions + row).to(tl.int32)
        ori = tl.load(lengths + row)
        last = tl.load(query_start + 1)
        used = tl.load(seq_lens)
        visible = tl.where(row < last, tl.maximum(0, tl.minimum(pos + 1, used)), 0)
        compressed = tl.minimum(512, visible // RATIO)
        tiles = (ori + 127) // 128 + (compressed + 127) // 128
        parts = tl.where(tiles >= 3, tiles, 1)
    else:
        parts = tl.full([256], 1, tl.int32)
    # Whole rows never split when they contain fewer than three tiles.
    # Batch 0 starts at absolute row 0, so no batch-relative rebasing is needed.
    tail = part + 1 >= parts
    fa_data = tl.where(col == 0, 1, 0)
    fa_data = tl.where(col == 2, row, fa_data)
    fa_data = tl.where(col == 3, part, fa_data)
    fa_data = tl.where(col == 5, row + tail.to(tl.int32), fa_data)
    fa_data = tl.where((col == 6) & (~tail), part + 1, fa_data)
    fa_data = tl.where(col == 7, logical, fa_data)
    if PACKED and RATIO > 0:
        boundary = (core == 4) | (core == 13)
        prev = tl.where(boundary, row - 1, 0)
        prev_pos = tl.load(positions + prev).to(tl.int32)
        prev_ori = tl.load(lengths + prev)
        prev_visible = tl.where(prev < last, tl.maximum(0, tl.minimum(prev_pos + 1, used)), 0)
        # Five tiles require a nonempty SWA segment and more than 384 compressed tokens.
        join = boundary & (prev_ori > 0) & ((prev_visible // RATIO) > 384)
        # Change only the beginning of the FA interval. Its end is still
        # the end of the next row's first part, including a whole short row.
        fa_data = tl.where(join & (col == 2), prev, fa_data)
        fa_data = tl.where(join & (col == 3), 4, fa_data)
        fa_data = tl.where(join & (col == 7), logical - 1, fa_data)
    value = tl.where(fa & (part < parts), fa_data, 0)
    if RATIO > 0:
        enable = fd & (parts > 1)
        f = fd_col % 8
        fields = tl.where(f == 0, 1, 0)
        fields = tl.where(f == 2, row, fields)
        fields = tl.where(f == 3, row * 5, fields)
        fields = tl.where(f == 4, parts, fields)
        fields = tl.where((f == 5) & (fd_col >= 8), 8, fields)
        fields = tl.where(f == 6, 8, fields)
        value = tl.where(enable, fields, value)
        count = 2 * tl.sum((counter & (parts > 1)).to(tl.int32), axis=0)
        value = tl.where(i == 900, count, value)
    tl.store(out + i, value)


@triton.jit
def _decode_plan_kernel(out, positions, lengths, seq_lens, query_start, RATIO: tl.constexpr, PACKED: tl.constexpr):
    _write_decode_plan(out, positions, lengths, seq_lens, query_start, RATIO, tl.program_id(0), PACKED)


def _pack_boundaries(plan):
    from .qsmla_n8 import _get_cube_core_num

    cores = _get_cube_core_num(plan.device)
    if cores < 28:
        raise ValueError("The six-row split plan needs at least 28 resident Cube cores")
    return cores < 30


def build_decode_plan(out, positions, lengths, seq_lens, query_start, ratio):
    _decode_plan_kernel[(4,)](out, positions, lengths, seq_lens, query_start, RATIO=ratio, PACKED=_pack_boundaries(out))


@triton.jit
def _decode_five(
    swa,
    c1,
    c2,
    pos,
    lengths,
    seq,
    cu,
    q1,
    index1,
    table1,
    cu1,
    lens1,
    full1,
    q2,
    index2,
    table2,
    cu2,
    lens2,
    rem,
    full2,
    LIMIT: tl.constexpr,
    PACKED: tl.constexpr,
):
    worker = tl.program_id(0)
    if worker < 4:
        _write_decode_plan(swa, pos, lengths, seq, cu, 0, worker, PACKED)
    elif worker < 8:
        _write_decode_plan(c1, pos, lengths, seq, cu, 1, worker - 4, PACKED)
    elif worker < 12:
        _write_decode_plan(c2, pos, lengths, seq, cu, 2, worker - 8, PACKED)
    elif worker == 12:
        _write_qli_decode_plan(q1, index1, table1, cu1, lens1, None, LIMIT, full1)
    else:
        _write_qli_decode_plan(q2, index2, table2, cu2, lens2, rem, LIMIT, full2)


def build_five_decode_plans(plans, positions, lengths, seq_lens, query_start, pair):
    q1, table1, cu1, lens1, _, full1 = pair[1]
    q2, table2, cu2, lens2, rem, full2 = pair[2]
    _decode_five[(14,)](
        plans[0],
        plans[1],
        plans[2],
        positions,
        lengths,
        seq_lens,
        query_start,
        q1,
        *table1,
        cu1,
        lens1,
        full1,
        q2,
        *table2,
        cu2,
        lens2,
        rem,
        full2,
        LIMIT=_LIMIT,
        PACKED=_pack_boundaries(plans[0]),
    )


run_decode_plan = build_decode_plan
