# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Two local Engram table shards, with an optional TP8 gather."""

import torch
import triton
import triton.language as tl

from .._internal.checks import check_device, check_tensor
from ..comm import UbMemWindowContext
from .hash_triton import _check_hash_inputs


@triton.jit
def _decode_e8m0(scale):
    # E8M0 has no sign or mantissa. 0 is 2^-127 (not FP32 zero),
    # and 255 is NaN (not FP32 infinity).
    # Ascend byte loads can sign-extend values >= 128 during widening.
    exponent = scale.to(tl.int32) & 0xFF
    bits = exponent << 23
    bits = tl.where(exponent == 0, 0x00400000, bits)
    bits = tl.where(exponent == 255, 0x7FC00000, bits)
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _pair_one_row(
    row,
    slot,
    codes,
    scales,
    hashes,
    dst,
    lower,
    upper,
    HEAD: tl.constexpr,
    MX: tl.constexpr,
):
    # Hashes are token-major. The collective expects contiguous layer-major rows.
    src = tl.load(hashes + (row // 3) * 48 + slot * 24 + HEAD + row % 3).to(tl.int64)
    owned = (src >= lower) & (src < upper)
    local = tl.where(owned, src - lower, 0).to(tl.int64)
    col = tl.arange(0, 256)
    values = tl.load(codes + local * 256 + col).to(tl.float32)
    factor = tl.load(scales + local * 8 + col // 32)
    if MX:
        factor = _decode_e8m0(factor)
    res = (values * factor).to(tl.bfloat16)
    tl.store(dst + (slot * 18 + row) * 256 + col, tl.where(owned, res, tl.zeros_like(res)))


@triton.jit
def _pair_lookup6(w0, s0, w1, s1, hashes, dst, lo0, hi0, lo1, hi1, HEAD: tl.constexpr, MX: tl.constexpr):
    pid = tl.program_id(0)
    if pid < 18:
        _pair_one_row(pid, 0, w0, s0, hashes, dst, lo0, hi0, HEAD, MX)
    else:
        _pair_one_row(pid - 18, 1, w1, s1, hashes, dst, lo1, hi1, HEAD, MX)


@triton.jit
def _opt67_hash_pair6(
    ids,
    positions,
    qsl,
    valid_count,
    history,
    token_map,
    mult,
    primes,
    offsets,
    dst,
    active,
    w0,
    s0,
    w1,
    s1,
    lo0,
    hi0,
    lo1,
    hi1,
    PAD: tl.constexpr,
    IMAGE: tl.constexpr,
    IMAGE_PAD: tl.constexpr,
    ROWS: tl.constexpr,
    SEARCH: tl.constexpr,
    HEAD: tl.constexpr,
    MX: tl.constexpr,
):
    # TP8 only needs this rank's three consecutive heads in each layer.
    pid = tl.program_id(0)
    t = pid % 18 // 3
    head = HEAD + pid % 3
    group = head // 8
    valid = t < tl.load(valid_count)
    tl.static_assert(ROWS == 4)
    req = (
        (t >= tl.load(qsl + 1)).to(tl.int32)
        + (t >= tl.load(qsl + 2)).to(tl.int32)
        + (t >= tl.load(qsl + 3)).to(tl.int32)
    )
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
    if pid % 3 == 0:
        first_token = tl.where(pos >= start, tl.load(ids + t), 0)
        keep = valid & (first_token != IMAGE) & (first_token != IMAGE_PAD)
        tl.store(active + t, keep)
    compressed = tl.load(token_map + tl.where(valid & known & ~dead, raw, 0))
    blocked = ~valid | (prev < 0) | (known & (dead | (compressed == -1)))
    first = tl.min(tl.where(blocked, shift, 4), 0)
    value = tl.where((shift >= first) | ~known, PAD, compressed)
    terms = value.to(tl.int64) * tl.load(mult + 0 * 4 + shift)
    rolling = tl.xor_sum(tl.where(shift <= group + 1, terms, terms * 0), 0)
    idx = 0 * 24 + head
    src = (rolling % tl.load(primes + idx) + tl.load(offsets + idx)).to(tl.int32).to(tl.int64)
    col_idx = tl.arange(0, 256)
    owned = (src >= lo0) & (src < hi0)
    local = tl.where(owned, src - lo0, 0).to(tl.int64)
    values = tl.load(w0 + local * 256 + col_idx).to(tl.float32)
    factor = tl.load(s0 + local * 8 + col_idx // 32)
    if MX:
        factor = _decode_e8m0(factor)
    result = (values * factor).to(tl.bfloat16)
    tl.store(dst + (pid + 0) * 256 + col_idx, tl.where(owned, result, tl.zeros_like(result)))
    terms = value.to(tl.int64) * tl.load(mult + 1 * 4 + shift)
    rolling = tl.xor_sum(tl.where(shift <= group + 1, terms, terms * 0), 0)
    idx = 1 * 24 + head
    src = (rolling % tl.load(primes + idx) + tl.load(offsets + idx)).to(tl.int32).to(tl.int64)
    col_idx = tl.arange(0, 256)
    owned = (src >= lo1) & (src < hi1)
    local = tl.where(owned, src - lo1, 0).to(tl.int64)
    values = tl.load(w1 + local * 256 + col_idx).to(tl.float32)
    factor = tl.load(s1 + local * 8 + col_idx // 32)
    if MX:
        factor = _decode_e8m0(factor)
    result = (values * factor).to(tl.bfloat16)
    tl.store(dst + (pid + 18) * 256 + col_idx, tl.where(owned, result, tl.zeros_like(result)))


def _tables(ref, w0, s0, w1, s1, lo0, lo1, head):
    if not 0 <= head <= 21 or w0.dtype != w1.dtype or s0.dtype != s1.dtype:
        raise ValueError("Expected three consecutive heads with matching table encodings")
    check_device(ref, w0, w1, s0, s1)
    if (w0.dtype, s0.dtype) not in ((torch.float8_e4m3fn, torch.uint8), (torch.int8, torch.float32)):
        raise TypeError("Expected E4M3/E8M0 or INT8/FP32 tables")
    for w, s in ((w0, s0), (w1, s1)):
        if w.ndim != 2 or w.shape[0] == 0:
            raise ValueError("Each Engram shard must have a nonempty row dimension")
        check_tensor(w, (w.shape[0], 256))
        check_tensor(s, (w.shape[0], 8))
    return (w0, s0, w1, s1, lo0, lo0 + w0.shape[0], lo1, lo1 + w1.shape[0]), w0.dtype == torch.float8_e4m3fn


def lookup_pair(
    hashes: torch.Tensor,
    w0: torch.Tensor,
    s0: torch.Tensor,
    w1: torch.Tensor,
    s1: torch.Tensor,
    *,
    start0: int,
    start1: int,
    head: int,
) -> torch.Tensor:
    """Map [6,2,24] int32 hashes to contiguous local BF16 [12,3,256] in layer order."""
    check_tensor(hashes, (6, 2, 24), torch.int32)
    args, mx = _tables(hashes, w0, s0, w1, s1, start0, start1, head)
    dst = torch.empty((12, 3, 256), device=hashes.device, dtype=torch.bfloat16)
    _pair_lookup6[(36,)](w0, s0, w1, s1, hashes, dst, *args[4:], head, mx)
    return dst


def run_engram_hash_and_lookup(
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
    w0: torch.Tensor,
    s0: torch.Tensor,
    w1: torch.Tensor,
    s1: torch.Tensor,
    *,
    start0: int,
    start1: int,
    head: int,
    pad_id: int,
    image_id: int,
    image_pad_id: int,
    ubmem_ctx: UbMemWindowContext | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute both six-row BF16 tables with one launch and update active in place.

    Each shard supplies three 256-wide heads. Pass a TP8 context to gather
    24 heads per token. The four request slots include padded graph entries.
    """
    rows = _check_hash_inputs(ids, positions, qsl, valid, history, token_map, multipliers, primes, offsets, active)
    if rows != 4:
        raise ValueError("Fused dual-table lookup requires four padded request slots")
    args, mx = _tables(ids, w0, s0, w1, s1, start0, start1, head)
    local = torch.empty((12, 3, 256), device=ids.device, dtype=torch.bfloat16)
    _opt67_hash_pair6[(18,)](
        ids,
        positions,
        qsl,
        valid,
        history,
        token_map,
        multipliers,
        primes,
        offsets,
        local,
        active,
        *args,
        pad_id,
        image_id,
        image_pad_id,
        rows,
        rows.bit_length(),
        head,
        mx,
    )
    output = ubmem_ctx.all_gather_dim(local, dim=1) if ubmem_ctx is not None else local
    return output[:6], output[6:]
