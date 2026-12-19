# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Six-token rolling hashes with padded request endpoints."""

import torch
import triton
import triton.language as tl

from .._internal.checks import check_device, check_tensor


@triton.jit
def _engram_hash6(
    ids,
    positions,
    qsl,
    valid_count,
    history,
    token_map,
    mult,
    primes,
    offsets,
    out,
    active,
    PAD: tl.constexpr,
    IMAGE: tl.constexpr,
    IMAGE_PAD: tl.constexpr,
    ROWS: tl.constexpr,
    SEARCH: tl.constexpr,
    BLOCKED_MASK: tl.constexpr,
):
    # One program per (token, layer, n-gram order). Keep the request
    # upper_bound identical even for repeated endpoints in a padded graph.
    pid = tl.program_id(0)
    t = pid // 6
    group = pid % 3
    layer = pid // 3 % 2
    valid = t < tl.load(valid_count)
    lo = t * 0
    hi = lo + ROWS
    for _ in tl.static_range(SEARCH):
        mid = (lo + hi) // 2
        end = tl.load(qsl + tl.minimum(mid + 1, ROWS))
        right = t >= end
        advancing = lo < hi
        lo = tl.where(advancing & right, mid + 1, lo)
        hi = tl.where(advancing & ~right, mid, hi)
    req = tl.minimum(lo, ROWS - 1)
    start = tl.load(positions + tl.minimum(tl.load(qsl + req), 5))
    pos = tl.load(positions + t)
    shift = tl.arange(0, 4)
    prev = pos - shift
    current = prev >= start
    col = start - 1 - prev
    batch = tl.load(ids + tl.maximum(t - shift, 0))
    prior = tl.load(history + req * 3 + tl.minimum(tl.maximum(col, 0), 2))
    known = current | ((col < 3) & (col >= 0) & (prior >= 0))
    raw = tl.where(current, batch, prior)
    dead = (raw == IMAGE) | (raw == IMAGE_PAD)
    if pid % 6 == 0:
        first_token = tl.where(pos >= start, tl.load(ids + t), 0)
        keep = valid & (first_token != IMAGE) & (first_token != IMAGE_PAD)
        tl.store(active + t, ~keep if BLOCKED_MASK else keep)
    compressed = tl.load(token_map + tl.where(valid & known & ~dead, raw, 0))
    blocked = ~valid | (prev < 0) | (known & (dead | (compressed == -1)))
    first = tl.min(tl.where(blocked, shift, 4), 0)
    value = tl.where((shift >= first) | ~known, PAD, compressed)
    terms = value.to(tl.int64) * tl.load(mult + layer * 4 + shift)
    rolling = tl.xor_sum(tl.where(shift <= group + 1, terms, terms * 0), 0)
    h = tl.arange(0, 8)
    idx = layer * 24 + group * 8 + h
    prime = tl.load(primes + idx)
    base = tl.load(offsets + idx)
    tl.store(out + t * 48 + idx, rolling % prime + base)


def _check_hash_inputs(ids, positions, qsl, valid, history, token_map, mult, primes, offsets, active):
    rows = qsl.numel() - 1
    if rows < 1 or valid.numel() != 1 or active.numel() < 6 or primes.numel() != 48 or offsets.numel() != 48:
        raise ValueError("Expected at least one request, 48 hash heads and six mask entries")
    check_tensor(ids, (6,), torch.int32)
    check_tensor(positions, (6,), torch.int64)
    check_tensor(qsl, (rows + 1,), torch.int32)
    check_tensor(history, (rows, 3), torch.int32)
    check_tensor(valid, dtype=torch.int32)
    check_tensor(active, dtype=torch.bool)
    check_tensor(mult, (2, 4))
    for table in (token_map, primes, offsets):
        check_tensor(table)
    check_device(ids, positions, qsl, valid, history, token_map, mult, primes, offsets, active)
    return rows


def run_engram_hash(
    ids: torch.Tensor,
    positions: torch.Tensor,
    qsl: torch.Tensor,
    valid: torch.Tensor,
    history: torch.Tensor,
    token_map: torch.Tensor,
    multipliers: torch.Tensor,
    primes: torch.Tensor,
    offsets: torch.Tensor,
    active: torch.Tensor,
    *,
    pad_id: int,
    image_id: int,
    image_pad_id: int,
    blocked_mask: bool = False,
) -> torch.Tensor:
    """Hash six int32 token IDs to [6,2,24] int32, writing the supplied bool mask.

    History is contiguous [requests,3] in reverse chronological order. Padded
    request boundaries and the valid token count stay on device during replay.
    """
    rows = _check_hash_inputs(ids, positions, qsl, valid, history, token_map, multipliers, primes, offsets, active)
    output = torch.empty((6, 2, 24), device=ids.device, dtype=torch.int32)
    _engram_hash6[(36,)](
        ids,
        positions,
        qsl,
        valid,
        history,
        token_map,
        multipliers,
        primes,
        offsets,
        output,
        active,
        pad_id,
        image_id,
        image_pad_id,
        rows,
        rows.bit_length() if rows > 1 else 0,
        blocked_mask,
    )
    return output
