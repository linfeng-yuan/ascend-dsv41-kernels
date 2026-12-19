# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Engram request history and graph-safe cache slot masking."""

import torch
import triton
import triton.language as tl

from .._internal.checks import check_device, check_tensor


@triton.jit
def _pad_v2_replayed_slots_kernel(
    slot_mappings_ptr,
    group_stride,
    cacheable_groups_ptr,
    query_start_loc_ptr,
    positions_ptr,
    replay_start_ptr,
    replay_window,
    pad_slot_id,
    NUM_GROUPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req = tl.program_id(0)
    start = tl.load(replay_start_ptr + req)
    if start <= 0:
        return
    begin = tl.load(query_start_loc_ptr + req)
    end = tl.load(query_start_loc_ptr + req + 1)
    for tok in range(begin, end, BLOCK):
        offsets = tok + tl.arange(0, BLOCK)
        pos = tl.load(positions_ptr + offsets, mask=offsets < end, other=0)
        replayed = (offsets < end) & (pos >= start) & (pos < start + replay_window)
        for i in tl.static_range(NUM_GROUPS):
            group = tl.load(cacheable_groups_ptr + i)
            tl.store(
                slot_mappings_ptr + group * group_stride + offsets,
                pad_slot_id,
                mask=replayed,
            )


@triton.jit
def _gather_lookback_kernel(
    lookback_ptr,
    idx_mapping_ptr,
    num_computed_tokens_ptr,
    all_token_ids_ptr,
    all_token_ids_stride,
    num_reqs,
    DEPTH: tl.constexpr,
    BLOCK_DEPTH: tl.constexpr,
    query_ptr=None,
    graph_query_ptr=None,
    valid_count_ptr=None,
    num_tokens=0,
):
    # One program per lookback row; rows past the batch are filled with -1.
    batch_idx = tl.program_id(0)
    if graph_query_ptr is not None:
        # Query has one more element than the history window. Preserve the
        # original prefix (including its end), and fill all remaining slots.
        end = tl.num_programs(0)
        q = tl.load(query_ptr + tl.minimum(batch_idx, num_reqs))
        tl.store(graph_query_ptr + batch_idx, tl.where(batch_idx <= num_reqs, q, num_tokens))
        if batch_idx == 0:
            last = tl.load(query_ptr + num_reqs)
            tl.store(graph_query_ptr + end, tl.where(end == num_reqs, last, num_tokens))
            tl.store(valid_count_ptr, num_tokens)
    in_batch = batch_idx < num_reqs
    req_state_idx = tl.load(idx_mapping_ptr + batch_idx, mask=in_batch, other=0)
    num_computed = tl.load(
        num_computed_tokens_ptr + req_state_idx,
        mask=in_batch,
        other=0,
    )

    offs = tl.arange(0, BLOCK_DEPTH)
    pos = num_computed - 1 - offs
    valid = in_batch & (offs < DEPTH) & (pos >= 0)
    # Ascend must not form an out-of-bounds GM address even for masked lanes.
    # Fresh requests have num_computed == 0, so clamp their negative history
    # positions before pointer arithmetic; the mask still yields -1 padding.
    safe_pos = tl.maximum(pos, 0)
    ids = tl.load(
        all_token_ids_ptr + req_state_idx * all_token_ids_stride + safe_pos,
        mask=valid,
        other=-1,
    )
    tl.store(lookback_ptr + batch_idx * DEPTH + offs, ids, mask=offs < DEPTH)


def run_engram_state_update(
    slots: torch.Tensor,
    groups: torch.Tensor,
    query_start_loc: torch.Tensor,
    positions: torch.Tensor,
    replay_start: torch.Tensor,
    *,
    num_reqs: int,
    replay_window: int,
    pad_slot_id: int,
) -> None:
    """Invalidate replayed slots in place in a [groups,tokens] unit-column-stride view."""
    if not num_reqs or replay_window <= 0 or not groups.numel():
        return
    if (
        num_reqs < 0
        or slots.ndim != 2
        or slots.stride(1) != 1
        or query_start_loc.numel() < num_reqs + 1
        or replay_start.numel() < num_reqs
    ):
        raise ValueError("Invalid slot or request capacity")
    check_device(slots, groups, query_start_loc, positions, replay_start)
    for tensor in (groups, query_start_loc, positions, replay_start):
        check_tensor(tensor)
    _pad_v2_replayed_slots_kernel[(num_reqs,)](
        slots,
        slots.stride(0),
        groups,
        query_start_loc,
        positions,
        replay_start,
        replay_window,
        pad_slot_id,
        NUM_GROUPS=groups.numel(),
        BLOCK=1024,
    )


def gather_lookback(
    history: torch.Tensor,
    idx_mapping: torch.Tensor,
    computed: torch.Tensor,
    all_token_ids: torch.Tensor,
    *,
    num_reqs: int,
    query: torch.Tensor | None = None,
    graph_query: torch.Tensor | None = None,
    valid_count: torch.Tensor | None = None,
    num_tokens: int = 0,
) -> None:
    """Write reversed int32 history [capacity,depth] and optional padded graph metadata."""
    check_tensor(history, dtype=torch.int32)
    capacity, depth = history.shape
    if (
        not 0 <= num_reqs <= capacity
        or min(capacity, depth) <= 0
        or idx_mapping.numel() < num_reqs
        or all_token_ids.ndim != 2
        or all_token_ids.stride(1) != 1
    ):
        raise ValueError("Invalid history capacity or token table stride")
    if any(x is not None for x in (query, graph_query, valid_count)):
        if (
            query is None
            or graph_query is None
            or valid_count is None
            or query.numel() < num_reqs + 1
            or graph_query.numel() < capacity + 1
            or valid_count.numel() != 1
        ):
            raise ValueError("Incomplete graph history metadata")
    check_device(history, idx_mapping, computed, all_token_ids, query, graph_query, valid_count)
    for tensor in (idx_mapping, computed, query, graph_query, valid_count):
        if tensor is not None:
            check_tensor(tensor)
    _gather_lookback_kernel[(capacity,)](
        history,
        idx_mapping,
        computed,
        all_token_ids,
        all_token_ids.stride(0),
        num_reqs,
        DEPTH=depth,
        BLOCK_DEPTH=triton.next_power_of_2(depth),
        query_ptr=query,
        graph_query_ptr=graph_query,
        valid_count_ptr=valid_count,
        num_tokens=num_tokens,
    )
