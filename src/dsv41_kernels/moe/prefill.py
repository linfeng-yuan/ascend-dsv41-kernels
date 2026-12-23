# SPDX-License-Identifier: Apache-2.0
"""TP8 eager target prefill. The six-row route group defines the numerical contract."""

import torch
import triton
import triton.language as tl

from .fp4_moe import KP, N_UP, TARGET_EXPERTS, TARGET_ROUTES, TARGET_TOKENS, TARGET_TOPK, H
from .prefill_cube import CHUNK_TOKENS, SLICES, compile_grouped_fp4
from .prefill_vector import compile_prefill_vector


@triton.jit
def _plan_routes(ids, probabilities, inverse, counts, ordered_prob, plan):
    # Sort within the *original* six tokens to recover the old dedup rank and
    # adaptive slice count. Global order only selects the physical GEMM row.
    lane = tl.arange(0, 64)
    base = tl.program_id(0) * 36
    live = lane < 36
    expert = tl.load(ids + base + lane, live, other=512).to(tl.int32)
    prob = tl.load(probabilities + base + lane, live, other=0.0).to(tl.float32)
    p16 = tl.minimum(tl.maximum(prob, 0.0).to(tl.int32, bitcast=True) >> 15, 65535)
    priority = (65535 - p16) * 64 + lane
    same = expert[:, None] == expert[None, :]
    earlier = priority[:, None] > priority[None, :]
    rank = tl.sum((same & earlier).to(tl.int32), axis=1)
    size = tl.sum(same.to(tl.int32), axis=1)
    smaller = expert[:, None] > expert[None, :]
    unique = tl.sum((smaller & (rank[None, :] == 0)).to(tl.int32), axis=1)
    ns = tl.where(size < 5, 4, tl.where(size == 5, tl.where(rank == 0, 4, 3), tl.where(rank < 4, 3, 2)))
    sorted_row = tl.load(inverse + base + lane, live, other=0).to(tl.int32)
    tl.store(counts + sorted_row, ns, live)
    tl.store(ordered_prob + sorted_row, prob, live)
    token = lane // 6
    # Dummy tail routes can repeat an ID, hence the explicit tie break.
    slot = tl.sum(((token[:, None] == token[None, :]) & (smaller | (same & earlier))).to(tl.int32), axis=1)
    code = sorted_row * 16 + (unique % 4) * 4 + (ns - 2)
    tl.store(plan + base + token * 6 + slot, code, live)


@triton.jit
def _combine(down, plan, result, BLOCK: tl.constexpr):
    tok = tl.program_id(0) // (5120 // BLOCK)
    col = tl.program_id(0) % (5120 // BLOCK) * BLOCK + tl.arange(0, BLOCK)
    a0 = tl.full((BLOCK,), 0.0, tl.float32)
    a1 = tl.full((BLOCK,), 0.0, tl.float32)
    a2 = tl.full((BLOCK,), 0.0, tl.float32)
    a3 = tl.full((BLOCK,), 0.0, tl.float32)
    for i in range(6):
        code = tl.load(plan + tok * 6 + i)
        src = down + (code // 16) * (5120 * 4) + col
        lane = (code >> 2) & 3
        slices = code & 3
        s01 = tl.load(src) + tl.load(src + 5120)
        s2 = tl.load(src + 10240)
        s23 = s2 + tl.load(src + 15360)
        val = tl.where(slices == 2, s01 + s23, tl.where(slices == 1, s01 + s2, s01))
        a0 = tl.where(lane == 0, a0 + val, a0)
        a1 = tl.where(lane == 1, a1 + val, a1)
        a2 = tl.where(lane == 2, a2 + val, a2)
        a3 = tl.where(lane == 3, a3 + val, a3)
    # Every lane in the reference stores BF16 before the final four-way sum.
    y = a0.to(tl.bfloat16).to(tl.float32) + a1.to(tl.bfloat16).to(tl.float32)
    y += a2.to(tl.bfloat16).to(tl.float32)
    y += a3.to(tl.bfloat16).to(tl.float32)
    tl.store(result + tok * 5120 + col, y.to(tl.bfloat16))


def _prefill_chunk(x, ids, prob, weights, factor, output, cores):
    import torch_npu

    tokens = x.shape[0]
    routes = tokens * TARGET_TOPK
    device = x.device

    def alloc(*shape, dtype=torch.uint8):
        return torch.empty(shape, dtype=dtype, device=device)

    values, order = torch.sort(ids.reshape(-1).float())
    ends = torch_npu.npu_moe_compute_expert_tokens(values.int(), TARGET_EXPERTS)
    ends = torch.nn.functional.pad(ends.int(), (1, 0))
    inverse = torch.empty_like(order, dtype=torch.int32)
    inverse.scatter_(0, order, torch.arange(routes, device=device, dtype=torch.int32))
    counts = torch.empty_like(inverse)
    plan = torch.empty_like(inverse)
    ordered_prob = alloc(routes, dtype=torch.float32)
    _plan_routes[(routes // TARGET_ROUTES,)](ids, prob, inverse, counts, ordered_prob, plan)

    q = alloc(tokens * SLICES, H // 2)
    sf = alloc(tokens * SLICES, H // 32)
    compile_prefill_vector(cores * 2, False)(x, q, sf)
    token_idx = order.int() // TARGET_TOPK

    def expand(plane):
        # Preserve the packed bytes. Route the four rows as a single activation.
        data = plane.view(torch.int32).view(tokens, -1)
        return data.index_select(0, token_idx).view(torch.uint8).view(routes * SLICES, -1)

    gu = alloc(routes * SLICES, N_UP, dtype=torch.bfloat16)
    compile_grouped_fp4(cores, False)(expand(q), expand(sf), weights.w13, weights.s13, ends, gu)
    dq = alloc(routes * SLICES, KP // 2)
    dsf = alloc(routes * SLICES, 32)
    compile_prefill_vector(cores * 2, True)(gu, ordered_prob, counts, dq, dsf, float(factor))
    del gu, q, sf
    down = alloc(routes * SLICES, H, dtype=torch.float32)
    compile_grouped_fp4(cores, True)(dq, dsf, weights.w2, weights.s2, ends, down)
    _combine[(tokens * 5,)](down, plan, output, BLOCK=1024)


def run_prefill(hidden, ids, probabilities, weights, factor, cores):
    """Bound scratch independently of prompt length, never split an original six-token group."""
    from .local_fp4 import pad_local_ids

    tokens = hidden.shape[0]
    pad = -tokens % TARGET_TOKENS
    ids = ids.to(torch.int64).contiguous()
    probabilities = probabilities.float().contiguous()
    if pad:
        hidden = torch.nn.functional.pad(hidden, (0, 0, 0, pad))
        ids = torch.nn.functional.pad(ids, (0, 0, 0, pad))
        probabilities = torch.nn.functional.pad(probabilities, (0, 0, 0, pad))
        pad_local_ids[(1,)](ids[-TARGET_TOKENS:], (TARGET_TOKENS - pad) * TARGET_TOPK, False, TARGET_ROUTES)
    out = torch.empty_like(hidden)
    for first in range(0, tokens, CHUNK_TOKENS):
        chunk = slice(first, first + CHUNK_TOKENS)
        _prefill_chunk(hidden[chunk], ids[chunk], probabilities[chunk], weights, factor, out[chunk], cores)
    return out[:tokens]
