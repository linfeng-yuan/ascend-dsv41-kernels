# SPDX-License-Identifier: Apache-2.0
"""Single-request TP8 ratio verification, for unmodified T=1 target/draft distributions."""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from .._internal.checks import check_device, check_tensor
from .._internal.core_grid import stream_grid
from .._internal.sampling import _TL_RAND_MIN, _murmur3_mix
from ..comm import UbMemWindowContext
from ..comm.config import DATA_OFFSET, SLOT_BYTES
from .rejection_sampler import greedy_sample, local_winners
from .step_staging import DraftStage
from .verify_dsl import compile_fused_verify, compile_resolve


@dataclass(frozen=True, slots=True)
class VerifyOutput:
    """Device-only result. Only the first num_sampled entries of each row are valid."""

    sampled_token_ids: torch.Tensor
    num_sampled: torch.Tensor
    num_rejected: torch.Tensor
    num_drafted: torch.Tensor | None = None
    num_verified: torch.Tensor | None = None
    staged: bool = False


@triton.jit
def _publish_stats(
    x,
    cache,
    stride0,
    stride1,
    idx,
    ids,
    order,
    pos,
    loc,
    prefill,
    seq,
    seeds,
    rank,
    header,
    win,
    bits,
    local_state,
    table,
    cu,
    counts,
    M: tl.constexpr,
    SLOT: tl.constexpr,
    DATA: tl.constexpr,
    COUNTS: tl.constexpr,
):
    # Publish directly into this rank's current slot. The kernel boundary
    # releases *all* writes before the second kernel sends ARRIVE.
    b = tl.program_id(0)
    epoch = tl.load(header + 8)
    base = DATA + (epoch & 7) * SLOT
    slot = tl.load(idx).to(tl.int64)
    if b < M * 8:
        r = b // 8
        tile = b % 8
        off = tile * 2048 + tl.arange(0, 2048)
        col = rank * 16160 + off
        valid = off < 16160
        src = tl.load(order + r + 1, mask=r < M - 1, other=0)
        draft = tl.load(ids + src, mask=r < M - 1, other=-1)
        p = tl.load(x + r * 16160 + off, mask=valid, other=-float("inf")).to(tl.float32)
        q = tl.load(cache + slot * stride0 + r * stride1 + col, mask=(r < M - 1) & valid, other=-float("inf")).to(
            tl.float32
        )
        pm = tl.max(p, 0)
        qm = tl.where(r < M - 1, tl.max(q, 0), 0.0)
        ps = tl.sum(tl.exp(p - tl.where(pm > -float("inf"), pm, 0.0)), 0)
        qs = tl.sum(tl.exp(q - tl.where(qm > -float("inf"), qm, 0.0)), 0)
        own = valid & (draft == col)
        dst = win + base + r * 64 + tile
        tl.store(dst, pm)
        tl.store(dst + 8, ps)
        tl.store(dst + 16, tl.sum(tl.where(own, p, 0.0), 0))
        tl.store(dst + 24, qm)
        tl.store(dst + 32, tl.where(r < M - 1, qs, 1.0))
        tl.store(dst + 40, tl.sum(tl.where(own, q, 0.0), 0))
    elif b == M * 8:
        # Only rank zero's random stream is used. Pre-mix the three shared
        # Murmur words while the other AIVs are reducing the vocabulary.
        rows = tl.arange(0, 8)
        src = tl.load(order + rows, mask=rows < M, other=0)
        here = tl.load(pos + src, mask=rows < M, other=0).to(tl.int32)
        nxt = tl.load(order + rows + 1, mask=rows < M - 1, other=0)
        draft = tl.load(ids + nxt, mask=rows < M - 1, other=-1)
        dpos = tl.load(pos + nxt, mask=rows < M - 1, other=0)
        local = tl.load(loc + rows + 1, mask=rows < M - 1, other=0)
        prompt = tl.load(prefill + slot)
        valid = (draft >= 0) & ~((local > 0) & (dpos - local < prompt))
        seed = tl.load(seeds + slot)
        u = tl.rand(tl.randint(seed, here), tl.full((8,), 0, tl.int32)).to(tl.float32)
        h = _murmur3_mix((seed ^ seed).to(tl.uint32), (seed & 0xFFFFFFFF).to(tl.uint32))
        h = _murmur3_mix(h, ((seed >> 32) & 0xFFFFFFFF).to(tl.uint32))
        h = _murmur3_mix(h, (here + tl.where(valid, 1 << 29, 0)).to(tl.uint32))
        dst = base + rows * 64 + 48
        tl.store(win + dst, tl.log(tl.maximum(u, _TL_RAND_MIN)), mask=rows < M)
        tl.store(bits + dst + 1, h.to(tl.int32), mask=rows < M)
        tl.store(bits + dst + 2, valid.to(tl.int32), mask=rows < M)
        tl.store(bits + dst + 3, draft.to(tl.int32), mask=rows < M)
        tl.store(local_state, slot.to(tl.int32))
        tl.store(local_state + 1, (tl.load(seq) < prompt).to(tl.int32))
    elif b == M * 8 + 1:
        if COUNTS:
            lane = tl.arange(0, 8)
            t = tl.load(table + slot * (M - 1) + lane, mask=lane < M - 1, other=-1)
            n = tl.sum((t != -1).to(tl.int32), 0).to(tl.int64)
            avail = (tl.load(cu + 1) - tl.load(cu) - 1).to(tl.int64)
            tl.store(counts, n)
            tl.store(counts + 1, tl.minimum(n, avail))


@triton.jit
def _restore_rows(cache, slots, records, index, rank, NROWS: tl.constexpr, UNPACK: tl.constexpr):
    # Read the current request slot on the device even during ACLGraph replay.
    row = tl.load(slots + index).to(tl.int64)
    valid = (row >= 0) & (row < NROWS)
    off = tl.program_id(0) * 2048 + tl.arange(0, 2048)
    if UNPACK:
        keep = valid & (off < 646400)
        tl.store(cache + row * 646400 + off, tl.load(records + off, mask=keep, other=0), mask=keep)
    else:
        src = row * 646400 + off // 16160 * 129280 + rank * 16160 + off % 16160
        v = tl.load(cache + src, mask=valid & (off < 80800), other=0.0)
        tl.store(records + off, v, mask=off < 80800)


def restore_draft_cache(cache: torch.Tensor, slots: torch.Tensor, ubmem_ctx: UbMemWindowContext) -> None:
    """Gather sharded BF16 [requests,5,129280] cache rows for a dense consumer in place."""
    check_device(cache, slots)
    check_tensor(cache, (cache.size(0), 5, 129280), torch.bfloat16)
    check_tensor(slots, (slots.numel(),))
    if slots.dtype not in (torch.int32, torch.int64):
        raise TypeError("Request slots must be integers")
    local = cache.new_empty((5, 16160))
    for i in range(slots.numel()):
        _restore_rows[(40,)](cache, slots, local, i, ubmem_ctx.rank, cache.size(0), False)
        dense = ubmem_ctx.all_gather_last_dim_2d(local)
        _restore_rows[(316,)](cache, slots, dense, i, ubmem_ctx.rank, cache.size(0), True)


@dataclass(frozen=True, slots=True)
class TP8VerifyRunner:
    """Fix the TP8 communicator and temperature policy before ACLGraph capture."""

    ubmem_ctx: UbMemWindowContext
    greedy: bool = False
    tagged: bool = True

    def __call__(
        self,
        logits: torch.Tensor,
        idx_mapping: torch.Tensor,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        logits_indices: torch.Tensor,
        local_pos: torch.Tensor,
        prefill: torch.Tensor,
        seq_lens: torch.Tensor,
        *,
        cache: torch.Tensor | None = None,
        seeds: torch.Tensor | None = None,
        table: torch.Tensor | None = None,
        cu: torch.Tensor | None = None,
        pairs: torch.Tensor | None = None,
        stage: DraftStage | None = None,
    ) -> VerifyOutput:
        """Verify one contiguous BF16 [6,16160] local shard, optionally staging the next draft."""
        return run_tp8_verify_and_sample(
            logits,
            idx_mapping,
            input_ids,
            positions,
            logits_indices,
            local_pos,
            prefill,
            seq_lens,
            ubmem_ctx=self.ubmem_ctx,
            greedy=self.greedy,
            tagged=self.tagged,
            cache=cache,
            seeds=seeds,
            table=table,
            cu=cu,
            pairs=pairs,
            stage=stage,
        )


def run_tp8_verify_and_sample(
    logits: torch.Tensor,
    idx_mapping: torch.Tensor,
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    logits_indices: torch.Tensor,
    local_pos: torch.Tensor,
    prefill: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    ubmem_ctx: UbMemWindowContext,
    greedy: bool = False,
    tagged: bool = True,
    cache: torch.Tensor | None = None,
    seeds: torch.Tensor | None = None,
    table: torch.Tensor | None = None,
    cu: torch.Tensor | None = None,
    pairs: torch.Tensor | None = None,
    stage: DraftStage | None = None,
) -> VerifyOutput:
    """Verify a single request using greedy pairs or unbiased temperature-one ratio sampling.

    Supply BF16 local logits [M,16160], M=6 (or 7 for the split ratio
    kernel), device indices, raw BF16 draft cache [requests,M-1,129280]
    and int64 request seeds. The optional [requests,M-1] draft table and
    [2] prefix counts must describe the same request as the device mapping.
    Only the contiguous six-row counted path supports fused post-stage.
    """
    ctx = ubmem_ctx
    x = logits
    m = x.shape[0]
    if m not in (6, 7) or (greedy and m != 6):
        raise ValueError("Expected six greedy or six/seven ratio rows")
    check_device(
        x,
        idx_mapping,
        input_ids,
        positions,
        logits_indices,
        local_pos,
        prefill,
        seq_lens,
        cache,
        seeds,
        table,
        cu,
        pairs,
    )
    check_tensor(x, (m, 16160), torch.bfloat16)
    check_tensor(idx_mapping, (1,))
    check_tensor(logits_indices, (m,), torch.int64)
    check_tensor(local_pos, (m,), torch.int32)
    check_tensor(seq_lens, (1,), torch.int32)
    check_tensor(input_ids, (input_ids.numel(),), torch.int32)
    check_tensor(positions, (positions.numel(),), torch.int64)
    check_tensor(prefill, (prefill.numel(),), torch.int32)
    integers = (torch.int32, torch.int64)
    if (
        idx_mapping.dtype not in integers
        or min(input_ids.numel(), positions.numel()) < m
        or not prefill.numel()
        or (table is None) != (cu is None)
    ):
        raise ValueError("Missing or invalid request metadata")
    if table is not None and cu is not None:
        check_tensor(table, (table.shape[0], m - 1))
        check_tensor(cu, (2,))
        if table.dtype not in integers or cu.dtype not in integers or not table.shape[0]:
            raise ValueError("Invalid request draft table")
    if greedy:
        if stage is not None:
            raise ValueError("Use separate draft staging after greedy sampling")
        pairs = local_winners(x) if pairs is None else pairs
        return VerifyOutput(
            *greedy_sample(
                ctx,
                pairs,
                input_ids,
                positions,
                logits_indices,
                local_pos,
                idx_mapping,
                prefill,
                seq_lens,
                table,
                cu,
                tagged=tagged,
            )
        )
    if cache is None or seeds is None or pairs is not None:
        raise ValueError("Ratio verification requires draft logits and request seeds, without greedy pairs")
    check_tensor(cache, (cache.shape[0], m - 1, 129280), torch.bfloat16, contiguous=False)
    if (
        not cache.shape[0]
        or cache.stride(2) != 1
        or cache.stride(1) < 129280
        or cache.stride(0) < (m - 1) * cache.stride(1)
    ):
        raise ValueError("Invalid draft cache stride")
    check_tensor(seeds, (seeds.numel(),), torch.int64)
    if not seeds.numel():
        raise ValueError("Expected at least one request seed")
    fused = m == 6 and table is not None and cu is not None and table.dtype == torch.int64 and cu.dtype == torch.int32
    if stage is not None and not fused:
        raise ValueError("Fused staging requires the six-row int64 table and int32 prefix counts")
    config, extra = stage.fused_arguments(x) if stage is not None else (None, ())
    if config is not None:
        extra = (*extra, *config)
    pause = ctx.config.poll_pause_cycles
    w = ctx.private_window() if fused and tagged else ctx.window
    if fused:
        grid = stream_grid(torch.npu.current_stream())
        resolve = compile_fused_verify(idx_mapping.dtype == torch.int64, config is not None, tagged, pause, grid)
    else:
        resolve = compile_resolve(m, pause)
    scratch = x.new_empty(72, dtype=torch.int32)
    sampled = x.new_empty(m, dtype=torch.int64)
    sizes = x.new_empty(2, dtype=torch.int32)
    counts = x.new_empty(2, dtype=torch.int64) if table is not None else sampled
    args = (x, cache.data_ptr(), cache.stride(0) * 2, cache.stride(1) * 2, scratch, sampled, sizes, w, ctx.rank)
    ctx.prepare_launch(x, aiv=grid.num_aiv if fused else 16)
    if fused:
        resolve(
            *args,
            idx_mapping,
            input_ids,
            logits_indices,
            positions,
            local_pos,
            prefill,
            seq_lens,
            seeds,
            table,
            cu,
            counts,
            *extra,
        )
    else:
        _publish_stats[(m * 8 + 2,)](
            x,
            cache,
            cache.stride(0),
            cache.stride(1),
            idx_mapping,
            input_ids,
            logits_indices,
            positions,
            local_pos,
            prefill,
            seq_lens,
            seeds,
            ctx.rank,
            w.view(torch.int64),
            w.view(torch.float32),
            w.view(torch.int32),
            scratch[64:],
            table if table is not None else idx_mapping,
            cu if cu is not None else idx_mapping,
            counts,
            m,
            SLOT_BYTES // 4,
            DATA_OFFSET // 4,
            table is not None,
            has_auto_blockify_blacklist_op=True,
        )
        resolve(*args)
    return VerifyOutput(
        sampled.view(1, m),
        sizes[:1],
        sizes[1:],
        counts[:1] if table is not None else None,
        counts[1:] if table is not None else None,
        stage is not None,
    )
