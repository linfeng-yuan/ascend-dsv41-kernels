# SPDX-License-Identifier: Apache-2.0
"""In-place 8-rank QLI-CP8 V2 (L2/8/14 C2 Source + L20 C1 Candidate Source).

V2 upgrades over V1:
- Pure 6-instruction SIMD 128->16 block-max inside L20 hot tile loop (zero SIMT
  switch / zero pipe barrier per tile) + score_ring_depth=4.
- Zero-stall single-vf radix _rank + UB flag-bitmap ascending compaction across
  CP=1, Phase 2 local Top-512, and Phase 4 global Token Top-512 & Block Top-2048
  (zero PIPE.V->PIPE.S scalar stalls).
- Exact CANN partial-tail-block promotion (eff % 8 != 0 -> last block priority
  0xFFFF) for 2048/2048 exact parity with CANN quant_lightning_indexer.
"""

import functools
from dataclasses import dataclass

import torch

try:
    from .._internal.core_grid import SUPPORTED_AIC, TRACK_F_GRID, CoreGrid, stream_grid
except ImportError:
    SUPPORTED_AIC = (28, 32, 36)

    @dataclass(frozen=True, slots=True)
    class CoreGrid:
        num_aic: int
        num_aiv: int

    TRACK_F_GRID = CoreGrid(32, 64)

    def stream_grid(stream, requested: CoreGrid | None = None) -> CoreGrid:
        quota = torch.npu.get_stream_limit(stream)
        cubes, vectors = quota["cube_core_num"], quota["vector_core_num"]
        grids = tuple(CoreGrid(n, n * 2) for n in reversed(SUPPORTED_AIC))
        for g in grids if requested is None else (requested,):
            if cubes >= g.num_aic and vectors >= g.num_aiv:
                return g
        raise RuntimeError(f"Insufficient MIX stream quota {cubes}/{vectors}")
from .._internal.sync_contract import (
    QLI_CP8_ARRIVE_READY,
    QLI_CP8_DONE_READY,
    QLI_CP8_PUB_READY,
    QLI_CP8_SCORE_READY,
)
from ..comm.config import (
    ARRIVE_OFFSET,
    CACHE_LINE_BYTES,
    DATA_OFFSET,
    DONE_OFFSET,
    EPOCH_OFFSET,
    FLAG_ROW_BYTES,
    NUM_SLOTS,
    PEER_TABLE_OFFSET,
    SLOT_BYTES,
    WINDOW_BYTES,
    WORLD_SIZE,
)

TOKEN_TOPK = 512
CANDIDATE_TOPK_BLOCKS = 2048
CANDIDATE_BLOCK_SIZE = 8
TILE_KEYS = 128
TILE_BLOCKS = TILE_KEYS // CANDIDATE_BLOCK_SIZE  # 16

CHUNK_TOKENS = 16384
MAX_LOCAL_TOKENS = 131072
MAX_LOCAL_BLOCKS = 16640
MAX_MERGED_TOKENS = WORLD_SIZE * TOKEN_TOPK  # 4096
MAX_MERGED_BLOCKS = 16640

DEFAULT_C2_CP8_THRESHOLD = 4096
DEFAULT_C1_CP8_THRESHOLD = 4096

TOKEN_KEYS_BYTES = TOKEN_TOPK * 2  # 1024 B
TOKEN_OFFS_BYTES = TOKEN_TOPK * 4  # 2048 B (int32 local offsets up to 131,072)
TOKEN_ROW_BYTES = TOKEN_KEYS_BYTES + TOKEN_OFFS_BYTES  # 3072 B
BLOCK_KEYS_BYTES = CANDIDATE_TOPK_BLOCKS * 2  # 4096 B
BLOCK_OFFS_BYTES = CANDIDATE_TOPK_BLOCKS * 2  # 4096 B
BLOCK_ROW_MAX_BYTES = BLOCK_KEYS_BYTES + BLOCK_OFFS_BYTES  # 8192 B (fits 6x8KB=48KB << 512KB SLOT_BYTES)

_SYNC_SCORE_READY = QLI_CP8_SCORE_READY
_SYNC_PUB_READY = QLI_CP8_PUB_READY
_SYNC_ARRIVE_READY = QLI_CP8_ARRIVE_READY
_SYNC_DONE_READY = QLI_CP8_DONE_READY

_CACHE_NOTALLOC_KEEP = 4
_DMA_EVENT_ID = 5
_POLL_PAUSE_CYCLES = 8
_LINE_WORDS = CACHE_LINE_BYTES // 8
_ROW_WORDS = WORLD_SIZE * _LINE_WORDS


@dataclass(frozen=True, slots=True)
class QliCp8Workspace:
    """Caller-owned device scratch buffers for QLI-CP8 (graph-capture safe)."""

    local_scores: torch.Tensor
    local_block_scores: torch.Tensor
    dummy_cand_out: torch.Tensor
    dummy_cand_lengths: torch.Tensor
    zero_residual: torch.Tensor


def allocate_qli_cp8_workspace(
    rows: int,
    device: torch.device | str,
    *,
    max_local_tokens: int = MAX_LOCAL_TOKENS,
) -> QliCp8Workspace:
    if rows not in (6, 7):
        raise ValueError(f"QLI-CP8 supports 6 or 7 decode rows, got {rows}")
    if max_local_tokens <= 0 or max_local_tokens % 256 != 0 or max_local_tokens > MAX_LOCAL_TOKENS:
        raise ValueError(f"max_local_tokens must be a multiple of 256 in (0, {MAX_LOCAL_TOKENS}]")
    local_scores = torch.empty((rows, max_local_tokens), dtype=torch.uint16, device=device)
    local_block_scores = torch.empty(
        (rows, max_local_tokens // CANDIDATE_BLOCK_SIZE), dtype=torch.uint16, device=device
    )
    dummy_cand_out = torch.empty((rows, CANDIDATE_TOPK_BLOCKS), dtype=torch.int32, device=device)
    dummy_cand_lengths = torch.empty((rows,), dtype=torch.int32, device=device)
    zero_residual = torch.zeros((1,), dtype=torch.int32, device=device)
    return QliCp8Workspace(
        local_scores=local_scores,
        local_block_scores=local_block_scores,
        dummy_cand_out=dummy_cand_out,
        dummy_cand_lengths=dummy_cand_lengths,
        zero_residual=zero_residual,
    )


def rank_tile_range(num_tiles: int, rank: int, world_size: int = WORLD_SIZE) -> tuple[int, int]:
    if not 0 <= rank < world_size:
        raise ValueError(f"rank must be in [0, {world_size}), got {rank}")
    return (num_tiles * rank) // world_size, (num_tiles * (rank + 1)) // world_size


def ubmem_payload_bytes(rows: int, candidate_source: bool) -> int:
    return rows * TOKEN_ROW_BYTES + (rows * BLOCK_ROW_MAX_BYTES if candidate_source else 0)


def bf16_to_order_key(scores_bf16: torch.Tensor) -> torch.Tensor:
    z = scores_bf16.to(torch.bfloat16) + torch.tensor(0.0, dtype=torch.bfloat16, device=scores_bf16.device)
    bits = z.view(torch.uint16).to(torch.int32)
    hi = bits ^ 0x8000
    lo = bits ^ 0xFFFF
    return torch.where(bits < 0x8000, hi, lo).to(torch.uint16)


def _exact_topk_order_keys(keys_u16: torch.Tensor, valid_count: int, k: int):
    n = min(valid_count, keys_u16.numel())
    out_idx = torch.full((k,), -1, dtype=torch.int32)
    out_keys = torch.zeros((k,), dtype=torch.uint16)
    if n <= 0:
        return out_idx, out_keys, 0
    if n <= k:
        idx = torch.arange(n, dtype=torch.int32)
        out_idx[:n] = idx
        out_keys[:n] = keys_u16[:n]
        return out_idx, out_keys, n
    vals = keys_u16[:n].to(torch.int64)
    order = torch.argsort(vals, descending=True, stable=True)[:k]
    chosen, _ = torch.sort(order)
    out_idx[:k] = chosen.to(torch.int32)
    out_keys[:k] = keys_u16[chosen]
    return out_idx, out_keys, k


def effective_row_limit(row: int, pos_row: int, size: int, live: int, residual: int, ratio: int) -> int:
    if row >= live or size <= 0:
        return 0
    if ratio == 2:
        seen = (size * 2 + residual - live + row + 1) // 2
        limit = max(0, min((pos_row + 1) // 2, size))
        return max(0, min(seen, limit))
    seen = size - live + row + 1
    return max(0, min(pos_row + 1, seen))


def reference_qli_cp1(
    order_keys: torch.Tensor,
    positions: torch.Tensor,
    cu: torch.Tensor,
    used: torch.Tensor,
    residual: torch.Tensor,
    *,
    ratio: int = 2,
    candidate_source: bool = False,
    topk: int = TOKEN_TOPK,
    candidate_topk_blocks: int = CANDIDATE_TOPK_BLOCKS,
    candidate_block_size: int = CANDIDATE_BLOCK_SIZE,
):
    rows = order_keys.shape[0]
    size = int(used.item())
    live = int(cu[1].item())
    res = int(residual.item()) if ratio == 2 else 0
    out = torch.full((rows, topk), -1, dtype=torch.int32)
    lens = torch.zeros((rows,), dtype=torch.int32)
    cand_out = torch.full((rows, candidate_topk_blocks), -1, dtype=torch.int32) if candidate_source else None
    cand_lens = torch.zeros((rows,), dtype=torch.int32) if candidate_source else None

    for r in range(rows):
        eff = effective_row_limit(r, int(positions[r].item()), size, live, res, ratio)
        if size <= topk or r >= live:
            cnt = min(eff, topk) if r < live else 0
            if cnt > 0:
                out[r, :cnt] = torch.arange(cnt, dtype=torch.int32)
            lens[r] = cnt
            if candidate_source:
                bcnt = min((eff + candidate_block_size - 1) // candidate_block_size, candidate_topk_blocks) if r < live else 0
                if bcnt > 0:
                    cand_out[r, :bcnt] = torch.arange(bcnt, dtype=torch.int32)
                cand_lens[r] = bcnt
            continue
        idx, _, cnt = _exact_topk_order_keys(order_keys[r, :eff], eff, topk)
        out[r] = idx
        lens[r] = cnt
        if candidate_source:
            num_blks = (eff + candidate_block_size - 1) // candidate_block_size
            if num_blks <= candidate_topk_blocks:
                if num_blks > 0:
                    cand_out[r, :num_blks] = torch.arange(num_blks, dtype=torch.int32)
                cand_lens[r] = num_blks
            else:
                row_pad = torch.zeros((num_blks * candidate_block_size,), dtype=torch.uint16)
                row_pad[:eff] = order_keys[r, :eff]
                blk_scores = (
                    row_pad.view(num_blks, candidate_block_size).to(torch.int32).max(dim=1).values.to(torch.uint16)
                )
                if eff % candidate_block_size != 0:
                    blk_scores[eff // candidate_block_size] = 0xFFFF
                bidx, _, bcnt = _exact_topk_order_keys(blk_scores, num_blks, candidate_topk_blocks)
                cand_out[r] = bidx
                cand_lens[r] = bcnt
    return out, lens, cand_out, cand_lens


def reference_qli_cp8_simulate(
    order_keys: torch.Tensor,
    positions: torch.Tensor,
    cu: torch.Tensor,
    used: torch.Tensor,
    residual: torch.Tensor,
    *,
    ratio: int = 2,
    candidate_source: bool = False,
    cp8_threshold: int = DEFAULT_C2_CP8_THRESHOLD,
    world_size: int = WORLD_SIZE,
):
    size = int(used.item())
    if size <= cp8_threshold:
        return reference_qli_cp1(order_keys, positions, cu, used, residual, ratio=ratio, candidate_source=candidate_source)
    rows = order_keys.shape[0]
    live = int(cu[1].item())
    res = int(residual.item()) if ratio == 2 else 0
    num_tiles = (size + TILE_KEYS - 1) // TILE_KEYS

    peer_tok_keys = torch.zeros((world_size, rows, TOKEN_TOPK), dtype=torch.uint16)
    peer_tok_offs = torch.full((world_size, rows, TOKEN_TOPK), -1, dtype=torch.int32)
    max_rank_blks = ((num_tiles + world_size - 1) // world_size) * TILE_BLOCKS
    peer_blk_scores = torch.zeros((world_size, rows, max_rank_blks), dtype=torch.uint16) if candidate_source else None

    for rank in range(world_size):
        t_start, t_end = rank_tile_range(num_tiles, rank, world_size)
        n_local = (t_end - t_start) * TILE_KEYS
        tok_base = t_start * TILE_KEYS
        for r in range(rows):
            eff = effective_row_limit(r, int(positions[r].item()), size, live, res, ratio)
            local_valid = max(0, min(eff - tok_base, n_local))
            if local_valid <= 0:
                continue
            local_slice = torch.zeros((n_local,), dtype=torch.uint16)
            local_slice[:local_valid] = order_keys[r, tok_base : tok_base + local_valid]
            lidx, lkeys, lcnt = _exact_topk_order_keys(local_slice, local_valid, TOKEN_TOPK)
            if lcnt > 0:
                peer_tok_keys[rank, r, :lcnt] = lkeys[:lcnt]
                peer_tok_offs[rank, r, :lcnt] = lidx[:lcnt].to(torch.int32)
            if candidate_source:
                local_blks = (t_end - t_start) * TILE_BLOCKS
                blk_max = local_slice.view(local_blks, CANDIDATE_BLOCK_SIZE).to(torch.int32).max(dim=1).values.to(torch.uint16)
                peer_blk_scores[rank, r, :local_blks] = blk_max

    out = torch.full((rows, TOKEN_TOPK), -1, dtype=torch.int32)
    lens = torch.zeros((rows,), dtype=torch.int32)
    cand_out = torch.full((rows, CANDIDATE_TOPK_BLOCKS), -1, dtype=torch.int32) if candidate_source else None
    cand_lens = torch.zeros((rows,), dtype=torch.int32) if candidate_source else None

    for r in range(rows):
        eff = effective_row_limit(r, int(positions[r].item()), size, live, res, ratio)
        merged_keys = peer_tok_keys[:, r, :].reshape(-1)
        merged_offs = peer_tok_offs[:, r, :].reshape(-1)
        valid_positions = torch.nonzero(merged_offs >= 0, as_tuple=False).squeeze(-1)
        n_valid = valid_positions.numel()
        if n_valid <= TOKEN_TOPK:
            chosen_pos, cnt = valid_positions, n_valid
        else:
            order = torch.argsort(merged_keys[valid_positions].to(torch.int64), descending=True, stable=True)[:TOKEN_TOPK]
            chosen_pos = valid_positions[torch.sort(order).values]
            cnt = TOKEN_TOPK
        for j in range(cnt):
            p_slot = int(chosen_pos[j].item())
            peer = p_slot // TOKEN_TOPK
            t_start, _ = rank_tile_range(num_tiles, peer, world_size)
            out[r, j] = t_start * TILE_KEYS + int(merged_offs[p_slot].item())
        lens[r] = cnt
        if candidate_source:
            total_valid_blks = (eff + CANDIDATE_BLOCK_SIZE - 1) // CANDIDATE_BLOCK_SIZE
            if total_valid_blks <= CANDIDATE_TOPK_BLOCKS:
                if total_valid_blks > 0:
                    cand_out[r, :total_valid_blks] = torch.arange(total_valid_blks, dtype=torch.int32)
                cand_lens[r] = total_valid_blks
            else:
                merged_blks = torch.zeros((num_tiles * TILE_BLOCKS,), dtype=torch.uint16)
                for peer in range(world_size):
                    t_start, t_end = rank_tile_range(num_tiles, peer, world_size)
                    b_start, b_cnt = t_start * TILE_BLOCKS, (t_end - t_start) * TILE_BLOCKS
                    if b_cnt > 0:
                        merged_blks[b_start : b_start + b_cnt] = peer_blk_scores[peer, r, :b_cnt]
                if eff % CANDIDATE_BLOCK_SIZE != 0:
                    merged_blks[eff // CANDIDATE_BLOCK_SIZE] = 0xFFFF
                bidx, _, bcnt = _exact_topk_order_keys(merged_blks, total_valid_blks, CANDIDATE_TOPK_BLOCKS)
                cand_out[r] = bidx
                cand_lens[r] = bcnt
    return out, lens, cand_out, cand_lens


@functools.lru_cache(32)
def compile_qli_cp8(
    rows: int,
    pages: int,
    pitch: int,
    cap: int,
    pdtype: torch.dtype,
    *,
    ratio: int = 2,
    candidate_source: bool = False,
    cp8_enabled: bool = True,
    cp8_threshold: int | None = None,
    score_ring_depth: int = 4,
    grid: CoreGrid = TRACK_F_GRID,
    poll_pause_cycles: int = _POLL_PAUSE_CYCLES,
):
    if rows not in (6, 7):
        raise ValueError(f"QLI-CP8 requires 6 or 7 rows, got {rows}")
    if ratio not in (1, 2):
        raise ValueError(f"ratio must be 1 or 2, got {ratio}")
    if candidate_source and ratio != 1:
        raise ValueError("candidate_source (L20 Top-2048 blocks) requires ratio == 1")
    if grid.num_aic not in SUPPORTED_AIC:
        raise ValueError(f"Unsupported AIC count {grid.num_aic}; expected one of {SUPPORTED_AIC}")
    if pdtype not in (torch.int32, torch.int64):
        raise ValueError(f"Unsupported positions dtype {pdtype}")
    if min(pages, pitch, cap) <= 0:
        raise ValueError("pages, pitch, and cap must be positive")
    if score_ring_depth not in (2, 4):
        raise ValueError("score_ring_depth must be 2 or 4")

    if cp8_threshold is None:
        cp8_threshold = DEFAULT_C2_CP8_THRESHOLD if ratio == 2 else DEFAULT_C1_CP8_THRESHOLD
    if cp8_enabled and not (1024 <= cp8_threshold <= CHUNK_TOKENS - 256):
        raise ValueError(f"cp8_threshold must be in [1024, {CHUNK_TOKENS - 256}], got {cp8_threshold}")
    if ubmem_payload_bytes(rows, candidate_source) > SLOT_BYTES:
        raise ValueError("Per-rank UB-Mem payload exceeds shared SLOT_BYTES")

    if (
        rows == 6
        and pdtype == torch.int64
        and ratio in (1, 2)
        and candidate_source == (ratio == 1)
        and cp8_enabled
        and cp8_threshold is None
        and score_ring_depth == 4
        and poll_pause_cycles == _POLL_PAUSE_CYCLES
    ):
        from .._internal import ascendc

        aot = ascendc.program(f"qli_cp8_c{ratio}", grid)
        if aot is not None:
            return aot
    import cannbotdsl as d
    from cannbotdsl import (
        PIPE,
        BlockSync,
        Buffer,
        MemLoc,
        RingBuffer,
        Tensor,
        copy_options,
        from_tensor,
        host,
        kernel,
        make_layout,
        mem_copy,
    )
    from cannbotdsl import dtypes as dt
    from cannbotdsl.lang.vf import vf
    from cannbotdsl.ops import reg, scalar
    from cannbotdsl.ops.arch import get_system_cycle
    from cannbotdsl.ops.sync import (
        cube_pipe_barrier,
        vec_pipe_barrier,
        vec_sync_block_arrive,
        vec_sync_block_wait,
        vec_sync_notify,
        vec_sync_pipe,
        vec_sync_wait,
    )
    from cannbotdsl.tensor import make_pointer, make_tensor, tile_slice

    blocks = grid.num_aic
    row_pairs = (rows + 1) // 2
    ntiles = blocks // row_pairs
    blk_slot_offset = rows * TOKEN_ROW_BYTES

    @d.jit
    def _gm_view_u64(address, count: d.Constexpr[int]):
        return make_tensor(make_pointer(dt.uint64, address, MemLoc.GM), make_layout((count,)))

    @d.jit
    def _gm_view_u16(address, count: d.Constexpr[int]):
        return make_tensor(make_pointer(dt.uint16, address, MemLoc.GM), make_layout((count,)))

    @d.jit
    def _scalar_to_dma():
        scalar.data_barrier()
        vec_sync_notify(PIPE.S, PIPE.MTE2, _DMA_EVENT_ID)
        vec_sync_wait(PIPE.S, PIPE.MTE2, _DMA_EVENT_ID)

    @d.jit
    def _dma_to_scalar():
        vec_sync_notify(PIPE.MTE2, PIPE.S, _DMA_EVENT_ID)
        vec_sync_wait(PIPE.MTE2, PIPE.S, _DMA_EVENT_ID)
        scalar.data_barrier(scope="ub")

    @d.jit
    def _peer_table(window: Tensor):
        return from_tensor(window, dt.uint32, make_layout((2 * WORLD_SIZE,)), offset=PEER_TABLE_OFFSET)

    @d.jit
    def _counter(window: Tensor):
        return from_tensor(window, dt.uint64, make_layout((1,)), offset=EPOCH_OFFSET)

    @d.jit
    def _publish_flag(peers: Tensor, rank_i64, row_offset, epoch):
        for peer in d.range_constexpr(WORLD_SIZE):
            if rank_i64 != peer:
                address = dt.int64(peers[peer]) + row_offset + rank_i64 * CACHE_LINE_BYTES
                scalar.vec_store_bypass(_gm_view_u64(address, 1).ptr(0), epoch)
        scalar.data_barrier(scope="gm")

    @d.jit
    def _poll_peers(window: Tensor, rank_i64, arrive_offset, next_slot, epoch):
        arrive = from_tensor(window, dt.uint32, make_layout((2 * _ROW_WORDS,)), offset=arrive_offset)
        done = from_tensor(
            window, dt.uint32, make_layout((2 * _ROW_WORDS,)), offset=DONE_OFFSET + next_slot * FLAG_ROW_BYTES
        )
        arrivals = Buffer(MemLoc.UB, dt.uint64, make_layout((_ROW_WORDS,)))
        releases = Buffer(MemLoc.UB, dt.uint64, make_layout((_ROW_WORDS,)))
        arrive_dma = from_tensor(arrivals, dt.uint32, make_layout((2 * _ROW_WORDS,)))
        done_dma = from_tensor(releases, dt.uint32, make_layout((2 * _ROW_WORDS,)))
        previous = dt.uint64(0)
        if epoch >= dt.uint64(NUM_SLOTS):
            previous = epoch - dt.uint64(NUM_SLOTS - 1)
        ready = dt.int32(0)
        while ready == 0:
            _scalar_to_dma()
            mem_copy(arrive_dma, arrive, options=copy_options(l2_cache_ctl=_CACHE_NOTALLOC_KEEP))
            mem_copy(done_dma, done, options=copy_options(l2_cache_ctl=_CACHE_NOTALLOC_KEEP))
            _dma_to_scalar()
            ready = dt.int32(1)
            for peer in d.range_constexpr(WORLD_SIZE):
                if rank_i64 != peer:
                    if arrivals[peer * _LINE_WORDS] < epoch or releases[peer * _LINE_WORDS] < previous:
                        ready = dt.int32(0)
            if ready == 0:
                until = get_system_cycle() + poll_pause_cycles
                while get_system_cycle() < until:
                    pass
        _scalar_to_dma()

    @d.jit
    def _rank_fast(keys: Tensor, length, topk_k: d.Constexpr[int], tmp: Tensor):
        """Zero-stall single-vf radix Top-K (identical to source_consumer._rank, generalized to K)."""
        with vf(mode="simd"):
            m = reg.full_mask(elem_bits=16)
            all8 = reg.full_mask(elem_bits=8)
            zero = reg.vdups(0, dt.uint16, mask=m)
            full = reg.vdups(65535, dt.uint16, mask=m)
            high = zero
            threshold = zero
            for digit in d.range_constexpr(2):
                c0 = zero
                c1 = zero
                for i in range(length // 256):
                    x = reg.vload(keys, i * 256)
                    y = reg.vload(keys, i * 256 + 128)
                    if d.const_expr(digit == 1):
                        xh = reg.vshr(x, 8, mask=m)
                        yh = reg.vshr(y, 8, mask=m)
                        x = reg.vselect(zero, x, cond_mask=reg.vlt(xh, high, mask=m))
                        y = reg.vselect(zero, y, cond_mask=reg.vlt(yh, high, mask=m))
                        x = reg.vselect(full, x, cond_mask=reg.vgt(xh, high, mask=m))
                        y = reg.vselect(full, y, cond_mask=reg.vgt(yh, high, mask=m))
                    low, hi = reg.vdeinterleave(
                        reg.vreinterpret_lanes(x, dt.uint8), reg.vreinterpret_lanes(y, dt.uint8)
                    )
                    vals = hi if d.const_expr(digit == 0) else low
                    c0 = reg.vhistogram_accumulate(c0, vals, mask=all8, bin=0)
                    c1 = reg.vhistogram_accumulate(c1, vals, mask=all8, bin=1)
                need = reg.vdups(length - (topk_k - 1), dt.uint16, mask=m)
                lo = reg.vselect(reg.varange(0, dt.uint16), full, cond_mask=reg.vge(c0, need, mask=m))
                hi = reg.vselect(reg.varange(128, dt.uint16), full, cond_mask=reg.vge(c1, need, mask=m))
                chosen = reg.vdup(reg.vreduce_min(reg.vmin(lo, hi, mask=m), mask=m), mask=m)
                if d.const_expr(digit == 0):
                    high = chosen
                else:
                    threshold = reg.vadd(reg.vshl(high, 8, mask=m), chosen, mask=m)
            u = reg.vsqueeze_and_storeunalign_init(tmp)
            for i in range(length // 128):
                reg.vsqueeze_and_storeunalign(
                    tmp,
                    0,
                    reg.varange(i * 128, dt.uint16),
                    u,
                    mask=reg.vgt(reg.vload(keys, i * 128), threshold, mask=m),
                )
            for i in range(length // 128):
                reg.vsqueeze_and_storeunalign(
                    tmp,
                    0,
                    reg.varange(i * 128, dt.uint16),
                    u,
                    mask=reg.veq(reg.vload(keys, i * 128), threshold, mask=m),
                )
            reg.vsqueeze_and_storeunalign_finalize(tmp, 0, u)
            reg.vmem_bar("vst_vld")

    @d.jit
    def _rank_and_sort_fast(
        keys: Tensor,
        padded_len,
        topk_k: d.Constexpr[int],
        tmp: Tensor,
        flags: Tensor,
        sorted_out: Tensor,
    ):
        """Zero-scalar-stall pure-SIMD exact Top-K sorted strictly ascending via UB flag compaction."""
        _rank_fast(keys, padded_len, topk_k, tmp)
        with vf(mode="simd"):
            m16 = reg.full_mask(elem_bits=16)
            zero16 = reg.vdups(0, dt.uint16, mask=m16)
            ones16 = reg.vdups(1, dt.uint16, mask=m16)
            for i in range(padded_len // 128):
                reg.vstore(flags, i * 128, zero16, m16)
            reg.vmem_bar("vst_vld")
            for j in d.range_constexpr(topk_k // 128):
                ix16 = reg.vload(tmp, j * 128)
                reg.vscatter(flags, ones16, ix16, mask=m16)
            reg.vmem_bar("vst_vld")
            u = reg.vsqueeze_and_storeunalign_init(sorted_out)
            for i in range(padded_len // 128):
                fl = reg.vload(flags, i * 128)
                reg.vsqueeze_and_storeunalign(
                    sorted_out, 0, reg.varange(i * 128, dt.uint16), u, mask=reg.veqs(fl, 1, mask=m16)
                )
            reg.vsqueeze_and_storeunalign_finalize(sorted_out, 0, u)
            reg.vmem_bar("vst_vld")

    @d.jit
    def _score_phase(
        q: Tensor,
        qs: Tensor,
        w: Tensor,
        k: Tensor,
        ks: Tensor,
        table: Tensor,
        pos: Tensor,
        cu: Tensor,
        used: Tensor,
        residual: Tensor,
        local_scores: Tensor,
        local_block_scores: Tensor,
        rank_id: dt.uint64,
    ):
        block = d.get_block_idx()
        sub = d.get_subblock_id()
        size = used[0]
        live = cu[1]
        num_tiles = (size + 127) // 128
        rank_i32 = dt.int32(rank_id)

        use_cp8 = dt.int32(0)
        if d.const_expr(cp8_enabled):
            if size > dt.int32(cp8_threshold):
                use_cp8 = dt.int32(1)
        t_start = dt.int32(0)
        t_end = num_tiles
        if use_cp8 == dt.int32(1):
            t_start = (num_tiles * rank_i32) // 8
            t_end = (num_tiles * (rank_i32 + 1)) // 8

        if size > dt.int32(TOKEN_TOPK):
            ql = Buffer(MemLoc.L1, dt.fp4x2_e2m1, make_layout((64, 128)), data_format="nz")
            kl = RingBuffer(MemLoc.L1, dt.fp4x2_e2m1, make_layout((128, 128)), depth=score_ring_depth, data_format="nz")
            qsl = Buffer(MemLoc.L1, dt.float8_e8m0, make_layout((4, 64)), data_format="nz")
            ksl = RingBuffer(MemLoc.L1, dt.float8_e8m0, make_layout((4, 128)), depth=score_ring_depth, data_format="nz")
            a = Buffer(MemLoc.L0A, dt.fp4x2_e2m1, make_layout((64, 128)))
            b = RingBuffer(MemLoc.L0B, dt.fp4x2_e2m1, make_layout((128, 128)), depth=score_ring_depth, data_format="nz")
            c = RingBuffer(MemLoc.L0C, dt.float32, make_layout((64, 128)), depth=score_ring_depth)
            bridge = RingBuffer(MemLoc.UB, dt.bfloat16, make_layout((32, 128)), depth=score_ring_depth)
            head = Buffer(MemLoc.UB, dt.float32, make_layout((1, 32)))
            weights = Buffer(MemLoc.UB, dt.bfloat16, make_layout((1, 32)))
            result = RingBuffer(MemLoc.UB, dt.uint16, make_layout((1, 128)), depth=score_ring_depth)
            if d.const_expr(candidate_source):
                blk_result = RingBuffer(MemLoc.UB, dt.uint16, make_layout((1, 128)), depth=score_ring_depth)

            group = block // ntiles
            part = block % ntiles
            first = min(group * 2, rows - 2)
            r = first + sub
            if block < ntiles * row_pairs and first < live:
                r_eff = dt.int32(0)
                if r < live:
                    if d.const_expr(ratio == 2):
                        r_seen = (size * 2 + residual[0] - live + dt.int32(r) + 1) // 2
                        r_lim = max(dt.int32(0), min((dt.int32(pos[r]) + 1) // 2, size))
                        r_eff = max(dt.int32(0), min(r_seen, r_lim))
                    else:
                        r_seen = size - live + dt.int32(r) + 1
                        r_lim = max(dt.int32(0), min(dt.int32(pos[r]) + 1, r_seen))
                        r_eff = max(dt.int32(0), r_lim)

                mem_copy(
                    from_tensor(ql, dt.uint8, make_layout((64, 64)), data_format="nz"),
                    q[first * 32 : first * 32 + 64, 0:64],
                )
                mem_copy(qsl.permute(1, 0), qs[first * 32 : first * 32 + 64, 0:4].view(dtype=dt.float8_e8m0))
                mem_copy(a, ql, options=copy_options(mx_scale=qsl.permute(1, 0)))
                mem_copy(head, w[r : r + 1, 0:32])
                with vf(mode="simd"):
                    fm = reg.update_mask(32)[0]
                    t = reg.vcast(reg.vload(head, 0), dt.bfloat16, mask=fm, reg_layout=reg.RegLayout.ZERO)
                    packed = reg.vpack(reg.vreinterpret_lanes(t, dt.uint32), dt.uint16, part="lower")
                    reg.vstore(weights, 0, reg.vreinterpret(packed, dt.bfloat16), reg.update_mask(32, elem_bits=16)[0])
                    reg.vmem_bar("vst_vld")

                for nt in d.range(t_start + part, t_end, ntiles, unroll=1):
                    if d.const_expr(ratio == 2):
                        page_data = kl.next_write()
                        page_sf = ksl.next_write()
                        for half in d.range_constexpr(2):
                            at = min(nt * 2 + half, (size - 1) // 64)
                            addr = dt.int64(table[0, at]) * dt.int64(k.stride[0])
                            kt = from_tensor(k, dt.fp4x2_e2m1, make_layout((64, 128)), offset=addr)
                            st = from_tensor(ks, dt.float8_e8m0, make_layout((64, 4)), offset=addr)
                            mem_copy(tile_slice(page_data, (64, 128), (half, 0)), kt)
                            mem_copy(tile_slice(page_sf, (4, 64), (0, half)), st.permute(1, 0))
                    else:
                        page = table[0, nt]
                        addr = dt.int64(page) * dt.int64(k.stride[0])
                        kt = from_tensor(k, dt.fp4x2_e2m1, make_layout((128, 128)), offset=addr)
                        st = from_tensor(ks, dt.float8_e8m0, make_layout((128, 4)), offset=addr)
                        mem_copy(kl.next_write(), kt)
                        mem_copy(ksl.next_write(), st.permute(1, 0))
                    mem_copy(b.next_write(), kl.next_read(), options=copy_options(mx_scale=ksl.next_read()))
                    acc = c.next_write()
                    d.matmul(acc, a, b.next_read(), init=True, mx_mode=True)
                    y = c.next_read()
                    dest = bridge.next_write()
                    mem_copy(dest, tile_slice(y, (32, 128), (0, 0)), options=copy_options(dst_subblock=0))
                    mem_copy(dest, tile_slice(y, (32, 128), (1, 0)), options=copy_options(dst_subblock=1))
                    qk = bridge.next_read()
                    value = result.next_write()
                    if d.const_expr(candidate_source):
                        bvalue = blk_result.next_write()
                    tile_base = nt * 128
                    rem = r_eff - tile_base
                    with vf(mode="simd"):
                        m = reg.full_mask(elem_bits=16)
                        zero = reg.vdups(0.0, dt.bfloat16, mask=m)
                        z = zero
                        for h in d.range(32, unroll=4):
                            hh = reg.vmaxs(reg.vload(qk, h * 128), 0.0, mask=m)
                            wt = reg.vload_broadcast(weights, h)
                            z = reg.vmadd(hh, wt, z, mask=m)
                        bits = reg.vreinterpret(reg.vadd(z, zero, mask=m), dt.uint16)
                        sign = reg.vdups(32768, dt.uint16, mask=m)
                        hi = reg.vbitwise_xor(bits, sign, mask=m)
                        lo = reg.vbitwise_xor(bits, reg.vdups(65535, dt.uint16, mask=m), mask=m)
                        key = reg.vselect(hi, lo, cond_mask=reg.vlt(bits, sign, mask=m))
                        if rem <= dt.int32(0):
                            key = reg.vdups(0, dt.uint16, mask=m)
                        elif rem < dt.int32(128):
                            key = reg.vselect(
                                key,
                                reg.vdups(0, dt.uint16, mask=m),
                                cond_mask=reg.vlts(reg.varange(0, dt.uint16), dt.uint16(rem), mask=m),
                            )
                        reg.vstore(value, 0, key, m)
                        if d.const_expr(candidate_source):
                            e1, o1 = reg.vdeinterleave(key, key)
                            m2 = reg.vmax(e1, o1, mask=m)
                            e2, o2 = reg.vdeinterleave(m2, m2)
                            m4 = reg.vmax(e2, o2, mask=m)
                            e3, o3 = reg.vdeinterleave(m4, m4)
                            m8 = reg.vmax(e3, o3, mask=m)
                            reg.vstore(bvalue, 0, m8, m)
                        reg.vmem_bar("vst_vld")
                    val = result.next_read()
                    if d.const_expr(candidate_source):
                        bval = blk_result.next_read()
                    local_nt = nt - t_start
                    if r >= group * 2:
                        mem_copy(local_scores[r : r + 1, local_nt * 128 : local_nt * 128 + 128], val)
                        if d.const_expr(candidate_source):
                            mem_copy(local_block_scores[r : r + 1, local_nt * 16 : local_nt * 16 + 16], bval[0:1, 0:16])
            vec_sync_block_arrive(PIPE.MTE3, _SYNC_SCORE_READY, mode=0)
            vec_sync_block_wait(PIPE.MTE2, _SYNC_SCORE_READY, mode=0)

    @d.jit
    def _merge_phase(
        pos: Tensor,
        cu: Tensor,
        used: Tensor,
        residual: Tensor,
        local_scores: Tensor,
        local_block_scores: Tensor,
        out: Tensor,
        lens: Tensor,
        cand_out: Tensor,
        cand_lens: Tensor,
        window: Tensor,
        rank_id: dt.uint64,
    ):
        if d.is_aiv():
            block = d.get_block_idx()
            sub = d.get_subblock_id()
            aiv_id = block * 2 + sub
            size = used[0]
            live = cu[1]
            num_tiles = (size + 127) // 128
            rank_i32 = dt.int32(rank_id)
            rank_i64 = dt.int64(rank_id)

            use_cp8 = dt.int32(0)
            if d.const_expr(cp8_enabled):
                if size > dt.int32(cp8_threshold):
                    use_cp8 = dt.int32(1)

            # Case A: Short prefix (size <= 512)
            if size <= dt.int32(TOKEN_TOPK):
                if aiv_id < rows:
                    row = aiv_id
                    eff = dt.int32(0)
                    if row < live:
                        if d.const_expr(ratio == 2):
                            r_seen = (size * 2 + residual[0] - live + dt.int32(row) + 1) // 2
                            r_lim = max(dt.int32(0), min((dt.int32(pos[row]) + 1) // 2, size))
                            eff = max(dt.int32(0), min(r_seen, r_lim))
                        else:
                            r_seen = size - live + dt.int32(row) + 1
                            eff = max(dt.int32(0), min(dt.int32(pos[row]) + 1, r_seen))
                    out_ub = Buffer(MemLoc.UB, dt.int32, make_layout((1, TOKEN_TOPK)))
                    tot_ub = Buffer(MemLoc.UB, dt.int32, make_layout((8,)))
                    with vf(mode="simd"):
                        fm = reg.full_mask()
                        for i in d.range_constexpr(TOKEN_TOPK // 64):
                            col = reg.varange(i * 64, dt.int32)
                            reg.vstore(
                                out_ub,
                                i * 64,
                                reg.vselect(col, reg.vdups(-1, dt.int32, mask=fm), cond_mask=reg.vlts(col, eff, mask=fm)),
                                fm,
                            )
                        reg.vstore_first(tot_ub, 0, reg.vdups(eff, dt.int32, mask=fm))
                        reg.vmem_bar("vst_vld")
                    mem_copy(out[row : row + 1, 0:TOKEN_TOPK], out_ub)
                    mem_copy(lens[row : row + 1,], tot_ub[0:1,])
                elif d.const_expr(candidate_source) and aiv_id < 2 * rows:
                    row = aiv_id - rows
                    eff = dt.int32(0)
                    if row < live:
                        eff = max(dt.int32(0), min(dt.int32(pos[row]) + 1, size - live + dt.int32(row) + 1))
                    num_blks = (eff + 7) // 8
                    cand_ub = Buffer(MemLoc.UB, dt.int32, make_layout((1, CANDIDATE_TOPK_BLOCKS)))
                    ctot_ub = Buffer(MemLoc.UB, dt.int32, make_layout((8,)))
                    with vf(mode="simd"):
                        fm = reg.full_mask()
                        for i in d.range_constexpr(CANDIDATE_TOPK_BLOCKS // 64):
                            col = reg.varange(i * 64, dt.int32)
                            reg.vstore(
                                cand_ub,
                                i * 64,
                                reg.vselect(col, reg.vdups(-1, dt.int32, mask=fm), cond_mask=reg.vlts(col, num_blks, mask=fm)),
                                fm,
                            )
                        reg.vstore_first(ctot_ub, 0, reg.vdups(num_blks, dt.int32, mask=fm))
                        reg.vmem_bar("vst_vld")
                    mem_copy(cand_out[row : row + 1, 0:CANDIDATE_TOPK_BLOCKS], cand_ub)
                    mem_copy(cand_lens[row : row + 1,], ctot_ub[0:1,])

            # Case B: CP=1 local path (512 < size <= cp8_threshold, zero UB-Mem overhead!)
            elif use_cp8 == dt.int32(0):
                n_local = num_tiles * 128
                padded_n = ((n_local + 255) // 256) * 256
                if aiv_id < rows:
                    row = aiv_id
                    eff = dt.int32(0)
                    if row < live:
                        if d.const_expr(ratio == 2):
                            r_seen = (size * 2 + residual[0] - live + dt.int32(row) + 1) // 2
                            r_lim = max(dt.int32(0), min((dt.int32(pos[row]) + 1) // 2, size))
                            eff = max(dt.int32(0), min(r_seen, r_lim))
                        else:
                            r_seen = size - live + dt.int32(row) + 1
                            eff = max(dt.int32(0), min(dt.int32(pos[row]) + 1, r_seen))
                    out_ub = Buffer(MemLoc.UB, dt.int32, make_layout((1, TOKEN_TOPK)))
                    tot_ub = Buffer(MemLoc.UB, dt.int32, make_layout((8,)))
                    if eff <= dt.int32(TOKEN_TOPK):
                        with vf(mode="simd"):
                            fm = reg.full_mask()
                            for i in d.range_constexpr(TOKEN_TOPK // 64):
                                col = reg.varange(i * 64, dt.int32)
                                reg.vstore(
                                    out_ub,
                                    i * 64,
                                    reg.vselect(col, reg.vdups(-1, dt.int32, mask=fm), cond_mask=reg.vlts(col, eff, mask=fm)),
                                    fm,
                                )
                            reg.vstore_first(tot_ub, 0, reg.vdups(eff, dt.int32, mask=fm))
                            reg.vmem_bar("vst_vld")
                    else:
                        keys_ub = Buffer(MemLoc.UB, dt.uint16, make_layout((CHUNK_TOKENS,)))
                        tmp_ub = Buffer(MemLoc.UB, dt.uint16, make_layout((CHUNK_TOKENS,)))
                        flags_ub = Buffer(MemLoc.UB, dt.uint16, make_layout((CHUNK_TOKENS,)))
                        win_ub = Buffer(MemLoc.UB, dt.uint16, make_layout((TOKEN_TOPK,)))
                        key_row = from_tensor(keys_ub, dt.uint16, make_layout((1, CHUNK_TOKENS)))
                        mem_copy(key_row[0:1, 0:n_local], local_scores[row : row + 1, 0:n_local])
                        vec_pipe_barrier(PIPE.ALL)
                        if padded_n > n_local:
                            with vf(mode="simd"):
                                m16 = reg.full_mask(elem_bits=16)
                                reg.vstore(keys_ub, n_local, reg.vdups(0, dt.uint16, mask=m16), m16)
                                reg.vmem_bar("vst_vld")
                        _rank_and_sort_fast(keys_ub, padded_n, TOKEN_TOPK, tmp_ub, flags_ub, win_ub)
                        with vf(mode="simd"):
                            fm = reg.full_mask()
                            for i in d.range_constexpr(TOKEN_TOPK // 64):
                                tok32 = reg.vreinterpret_lanes(
                                    reg.vload_unpack(win_ub, i * 64, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.int32
                                )
                                reg.vstore(out_ub, i * 64, tok32, fm)
                            reg.vstore_first(tot_ub, 0, reg.vdups(TOKEN_TOPK, dt.int32, mask=fm))
                            reg.vmem_bar("vst_vld")
                    mem_copy(out[row : row + 1, 0:TOKEN_TOPK], out_ub)
                    mem_copy(lens[row : row + 1,], tot_ub[0:1,])
                elif d.const_expr(candidate_source) and aiv_id < 2 * rows:
                    row = aiv_id - rows
                    eff = dt.int32(0)
                    if row < live:
                        eff = max(dt.int32(0), min(dt.int32(pos[row]) + 1, size - live + dt.int32(row) + 1))
                    num_blks = (eff + 7) // 8
                    cand_ub = Buffer(MemLoc.UB, dt.int32, make_layout((1, CANDIDATE_TOPK_BLOCKS)))
                    ctot_ub = Buffer(MemLoc.UB, dt.int32, make_layout((8,)))
                    if num_blks <= dt.int32(CANDIDATE_TOPK_BLOCKS):
                        with vf(mode="simd"):
                            fm = reg.full_mask()
                            for i in d.range_constexpr(CANDIDATE_TOPK_BLOCKS // 64):
                                col = reg.varange(i * 64, dt.int32)
                                reg.vstore(
                                    cand_ub,
                                    i * 64,
                                    reg.vselect(col, reg.vdups(-1, dt.int32, mask=fm), cond_mask=reg.vlts(col, num_blks, mask=fm)),
                                    fm,
                                )
                            reg.vstore_first(ctot_ub, 0, reg.vdups(num_blks, dt.int32, mask=fm))
                            reg.vmem_bar("vst_vld")
                    else:
                        b_local = num_tiles * TILE_BLOCKS
                        b_pad = ((b_local + 255) // 256) * 256
                        bkeys_ub = Buffer(MemLoc.UB, dt.uint16, make_layout((MAX_LOCAL_BLOCKS,)))
                        btmp_ub = Buffer(MemLoc.UB, dt.uint16, make_layout((MAX_LOCAL_BLOCKS,)))
                        bflg_ub = Buffer(MemLoc.UB, dt.uint16, make_layout((MAX_LOCAL_BLOCKS,)))
                        bwin_ub = Buffer(MemLoc.UB, dt.uint16, make_layout((CANDIDATE_TOPK_BLOCKS,)))
                        brow = from_tensor(bkeys_ub, dt.uint16, make_layout((1, MAX_LOCAL_BLOCKS)))
                        mem_copy(brow[0:1, 0:b_local], local_block_scores[row : row + 1, 0:b_local])
                        vec_pipe_barrier(PIPE.ALL)
                        if b_pad > b_local:
                            with vf(mode="simt", thread=256):
                                tid = dt.int32(d.simt.thread_idx()[0])
                                p_idx = b_local + tid
                                if p_idx < b_pad:
                                    bkeys_ub[p_idx] = dt.uint16(0)
                            vec_pipe_barrier(PIPE.ALL)
                        if (eff % 8) != dt.int32(0):
                            bkeys_ub[eff // 8] = dt.uint16(65535)
                            vec_pipe_barrier(PIPE.ALL)
                        _rank_and_sort_fast(bkeys_ub, b_pad, CANDIDATE_TOPK_BLOCKS, btmp_ub, bflg_ub, bwin_ub)
                        with vf(mode="simd"):
                            fm = reg.full_mask()
                            for i in d.range_constexpr(CANDIDATE_TOPK_BLOCKS // 64):
                                b32 = reg.vreinterpret_lanes(
                                    reg.vload_unpack(bwin_ub, i * 64, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.int32
                                )
                                reg.vstore(cand_ub, i * 64, b32, fm)
                            reg.vstore_first(ctot_ub, 0, reg.vdups(CANDIDATE_TOPK_BLOCKS, dt.int32, mask=fm))
                            reg.vmem_bar("vst_vld")
                    mem_copy(cand_out[row : row + 1, 0:CANDIDATE_TOPK_BLOCKS], cand_ub)
                    mem_copy(cand_lens[row : row + 1,], ctot_ub[0:1,])

            # Case C: In-Place 8-Rank QLI-CP8 (size > cp8_threshold)
            elif d.const_expr(cp8_enabled):
                epoch = scalar.load_bypass(_counter(window).ptr(0))
                slot = dt.int64(epoch) & (NUM_SLOTS - 1)
                slot_base = DATA_OFFSET + slot * SLOT_BYTES

                t_start = (num_tiles * rank_i32) // 8
                t_end = (num_tiles * (rank_i32 + 1)) // 8
                local_tiles = t_end - t_start
                n_local = local_tiles * 128
                padded_n = ((n_local + 255) // 256) * 256
                tok_base = t_start * 128

                # Phase 2: Zero-stall Local Top-512 (AIV 0..rows-1) || Block Publish (AIV rows..2*rows-1)
                if aiv_id < rows:
                    row = aiv_id
                    eff = dt.int32(0)
                    if row < live:
                        if d.const_expr(ratio == 2):
                            r_seen = (size * 2 + residual[0] - live + dt.int32(row) + 1) // 2
                            r_lim = max(dt.int32(0), min((dt.int32(pos[row]) + 1) // 2, size))
                            eff = max(dt.int32(0), min(r_seen, r_lim))
                        else:
                            r_seen = size - live + dt.int32(row) + 1
                            eff = max(dt.int32(0), min(dt.int32(pos[row]) + 1, r_seen))
                    local_valid = max(dt.int32(0), min(eff - tok_base, n_local))
                    pub_keys = Buffer(MemLoc.UB, dt.uint16, make_layout((TOKEN_TOPK,)))
                    pub_offs = Buffer(MemLoc.UB, dt.int32, make_layout((TOKEN_TOPK,)))
                    if local_valid <= dt.int32(0):
                        with vf(mode="simd"):
                            m16 = reg.full_mask(elem_bits=16)
                            fm = reg.full_mask()
                            zero16 = reg.vdups(0, dt.uint16, mask=m16)
                            neg1 = reg.vdups(-1, dt.int32, mask=fm)
                            for i in d.range_constexpr(TOKEN_TOPK // 128):
                                reg.vstore(pub_keys, i * 128, zero16, m16)
                            for i in d.range_constexpr(TOKEN_TOPK // 64):
                                reg.vstore(pub_offs, i * 64, neg1, fm)
                            reg.vmem_bar("vst_vld")
                    elif local_valid <= dt.int32(TOKEN_TOPK):
                        keys_ub = Buffer(MemLoc.UB, dt.uint16, make_layout((TOKEN_TOPK,)))
                        krow = from_tensor(keys_ub, dt.uint16, make_layout((1, TOKEN_TOPK)))
                        copy_len = min(n_local, dt.int32(TOKEN_TOPK))
                        mem_copy(krow[0:1, 0:copy_len], local_scores[row : row + 1, 0:copy_len])
                        vec_pipe_barrier(PIPE.ALL)
                        with vf(mode="simd"):
                            m16 = reg.full_mask(elem_bits=16)
                            fm = reg.full_mask()
                            zero16 = reg.vdups(0, dt.uint16, mask=m16)
                            neg1 = reg.vdups(-1, dt.int32, mask=fm)
                            for i in d.range_constexpr(TOKEN_TOPK // 128):
                                col16 = reg.varange(i * 128, dt.uint16)
                                is_v16 = reg.vlts(col16, dt.uint16(local_valid), mask=m16)
                                kv = reg.vload(keys_ub, i * 128)
                                reg.vstore(pub_keys, i * 128, reg.vselect(kv, zero16, cond_mask=is_v16), m16)
                            for i in d.range_constexpr(TOKEN_TOPK // 64):
                                col32 = reg.varange(i * 64, dt.int32)
                                is_v32 = reg.vlts(col32, local_valid, mask=fm)
                                reg.vstore(pub_offs, i * 64, reg.vselect(col32, neg1, cond_mask=is_v32), fm)
                            reg.vmem_bar("vst_vld")
                    elif n_local <= dt.int32(CHUNK_TOKENS):
                        keys_ub = Buffer(MemLoc.UB, dt.uint16, make_layout((CHUNK_TOKENS,)))
                        tmp_ub = Buffer(MemLoc.UB, dt.uint16, make_layout((CHUNK_TOKENS,)))
                        flags_ub = Buffer(MemLoc.UB, dt.uint16, make_layout((CHUNK_TOKENS,)))
                        win16_ub = Buffer(MemLoc.UB, dt.uint16, make_layout((TOKEN_TOPK,)))
                        krow = from_tensor(keys_ub, dt.uint16, make_layout((1, CHUNK_TOKENS)))
                        mem_copy(krow[0:1, 0:n_local], local_scores[row : row + 1, 0:n_local])
                        vec_pipe_barrier(PIPE.ALL)
                        if padded_n > n_local:
                            with vf(mode="simd"):
                                m16 = reg.full_mask(elem_bits=16)
                                reg.vstore(keys_ub, n_local, reg.vdups(0, dt.uint16, mask=m16), m16)
                                reg.vmem_bar("vst_vld")
                        _rank_and_sort_fast(keys_ub, padded_n, TOKEN_TOPK, tmp_ub, flags_ub, win16_ub)
                        with vf(mode="simt", thread=TOKEN_TOPK):
                            tid = dt.int32(d.simt.thread_idx()[0])
                            idx_val = dt.int32(win16_ub[tid])
                            pub_keys[tid] = keys_ub[idx_val]
                            pub_offs[tid] = idx_val
                        vec_pipe_barrier(PIPE.ALL)
                    else:
                        # Streaming 1M path: 16K-token chunks merged online into Top-512 in UB
                        keys_ub = Buffer(MemLoc.UB, dt.uint16, make_layout((CHUNK_TOKENS,)))
                        tmp_ub = Buffer(MemLoc.UB, dt.uint16, make_layout((CHUNK_TOKENS,)))
                        flags_ub = Buffer(MemLoc.UB, dt.uint16, make_layout((CHUNK_TOKENS,)))
                        win16_ub = Buffer(MemLoc.UB, dt.uint16, make_layout((TOKEN_TOPK,)))
                        mk_ub = Buffer(MemLoc.UB, dt.uint16, make_layout((2 * TOKEN_TOPK,)))
                        mo_ub = Buffer(MemLoc.UB, dt.int32, make_layout((2 * TOKEN_TOPK,)))
                        mwin_ub = Buffer(MemLoc.UB, dt.uint16, make_layout((TOKEN_TOPK,)))
                        krow = from_tensor(keys_ub, dt.uint16, make_layout((1, CHUNK_TOKENS)))
                        # Chunk 0 (16,384 tokens)
                        mem_copy(krow[0:1, 0:CHUNK_TOKENS], local_scores[row : row + 1, 0:CHUNK_TOKENS])
                        vec_pipe_barrier(PIPE.ALL)
                        _rank_and_sort_fast(keys_ub, dt.int32(CHUNK_TOKENS), TOKEN_TOPK, tmp_ub, flags_ub, win16_ub)
                        with vf(mode="simd"):
                            m16 = reg.full_mask(elem_bits=16)
                            fm = reg.full_mask()
                            for j in d.range_constexpr(TOKEN_TOPK // 128):
                                ix16 = reg.vload(win16_ub, j * 128)
                                reg.vstore(pub_keys, j * 128, reg.vgather(keys_ub, ix16, mask=m16), m16)
                            for i in d.range_constexpr(TOKEN_TOPK // 64):
                                ix32 = reg.vreinterpret_lanes(
                                    reg.vload_unpack(win16_ub, i * 64, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.int32
                                )
                                reg.vstore(pub_offs, i * 64, ix32, fm)
                            reg.vmem_bar("vst_vld")
                        # Subsequent 16K chunks up to n_local (<= 131,072 => at most 7 extra chunks)
                        for c_off in d.range(CHUNK_TOKENS, n_local, CHUNK_TOKENS):
                            if c_off < local_valid:
                                c_len = min(dt.int32(CHUNK_TOKENS), n_local - c_off)
                                c_pad = ((c_len + 255) // 256) * 256
                                mem_copy(krow[0:1, 0:c_len], local_scores[row : row + 1, c_off : c_off + c_len])
                                vec_pipe_barrier(PIPE.ALL)
                                if c_pad > c_len:
                                    with vf(mode="simd"):
                                        m16 = reg.full_mask(elem_bits=16)
                                        reg.vstore(keys_ub, c_len, reg.vdups(0, dt.uint16, mask=m16), m16)
                                        reg.vmem_bar("vst_vld")
                                if c_len <= dt.int32(TOKEN_TOPK):
                                    with vf(mode="simd"):
                                        m16 = reg.full_mask(elem_bits=16)
                                        fm = reg.full_mask()
                                        zero16 = reg.vdups(0, dt.uint16, mask=m16)
                                        neg1 = reg.vdups(-1, dt.int32, mask=fm)
                                        for j in d.range_constexpr(TOKEN_TOPK // 128):
                                            reg.vstore(mk_ub, j * 128, reg.vload(pub_keys, j * 128), m16)
                                            col16 = reg.varange(j * 128, dt.uint16)
                                            kv = reg.vload(keys_ub, j * 128)
                                            reg.vstore(
                                                mk_ub,
                                                TOKEN_TOPK + j * 128,
                                                reg.vselect(kv, zero16, cond_mask=reg.vlts(col16, dt.uint16(c_len), mask=m16)),
                                                m16,
                                            )
                                        for i in d.range_constexpr(TOKEN_TOPK // 64):
                                            reg.vstore(mo_ub, i * 64, reg.vload(pub_offs, i * 64), fm)
                                            col32 = reg.varange(i * 64, dt.int32)
                                            reg.vstore(
                                                mo_ub,
                                                TOKEN_TOPK + i * 64,
                                                reg.vselect(
                                                    reg.vadds(col32, c_off, mask=fm),
                                                    neg1,
                                                    cond_mask=reg.vlts(col32, c_len, mask=fm),
                                                ),
                                                fm,
                                            )
                                        reg.vmem_bar("vst_vld")
                                else:
                                    _rank_and_sort_fast(keys_ub, c_pad, TOKEN_TOPK, tmp_ub, flags_ub, win16_ub)
                                    with vf(mode="simd"):
                                        m16 = reg.full_mask(elem_bits=16)
                                        fm = reg.full_mask()
                                        for j in d.range_constexpr(TOKEN_TOPK // 128):
                                            reg.vstore(mk_ub, j * 128, reg.vload(pub_keys, j * 128), m16)
                                            ix16 = reg.vload(win16_ub, j * 128)
                                            reg.vstore(mk_ub, TOKEN_TOPK + j * 128, reg.vgather(keys_ub, ix16, mask=m16), m16)
                                        for i in d.range_constexpr(TOKEN_TOPK // 64):
                                            reg.vstore(mo_ub, i * 64, reg.vload(pub_offs, i * 64), fm)
                                            ix32 = reg.vreinterpret_lanes(
                                                reg.vload_unpack(win16_ub, i * 64, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                                dt.int32,
                                            )
                                            reg.vstore(mo_ub, TOKEN_TOPK + i * 64, reg.vadds(ix32, c_off, mask=fm), fm)
                                        reg.vmem_bar("vst_vld")
                                _rank_and_sort_fast(mk_ub, dt.int32(2 * TOKEN_TOPK), TOKEN_TOPK, tmp_ub, flags_ub, mwin_ub)
                                with vf(mode="simd"):
                                    m16 = reg.full_mask(elem_bits=16)
                                    fm = reg.full_mask()
                                    for j in d.range_constexpr(TOKEN_TOPK // 128):
                                        wx16 = reg.vload(mwin_ub, j * 128)
                                        reg.vstore(pub_keys, j * 128, reg.vgather(mk_ub, wx16, mask=m16), m16)
                                    for i in d.range_constexpr(TOKEN_TOPK // 64):
                                        wx32 = reg.vreinterpret_lanes(
                                            reg.vload_unpack(mwin_ub, i * 64, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.uint32
                                        )
                                        reg.vstore(pub_offs, i * 64, reg.vgather(mo_ub, wx32, mask=fm), fm)
                                    reg.vmem_bar("vst_vld")

                    row_slot_off = slot_base + row * TOKEN_ROW_BYTES
                    dst_keys = from_tensor(window, dt.uint16, make_layout((TOKEN_TOPK,)), offset=row_slot_off)
                    dst_offs = from_tensor(
                        window, dt.int32, make_layout((TOKEN_TOPK,)), offset=row_slot_off + TOKEN_KEYS_BYTES
                    )
                    mem_copy(dst_keys, pub_keys, options=copy_options(l2_cache_ctl=_CACHE_NOTALLOC_KEEP))
                    mem_copy(dst_offs, pub_offs, options=copy_options(l2_cache_ctl=_CACHE_NOTALLOC_KEEP))
                    vec_sync_pipe(PIPE.MTE3)
                elif d.const_expr(candidate_source) and aiv_id < 2 * rows:
                    row = aiv_id - rows
                    b_total = num_tiles * TILE_BLOCKS
                    b_local = local_tiles * TILE_BLOCKS
                    if b_total <= dt.int32(16384):
                        # Fast path (<=131K): direct raw block scores publish (0 extra overhead vs V2)
                        b_ub = Buffer(MemLoc.UB, dt.uint16, make_layout((1, CANDIDATE_TOPK_BLOCKS)))
                        mem_copy(b_ub[0:1, 0:b_local], local_block_scores[row : row + 1, 0:b_local])
                        vec_pipe_barrier(PIPE.ALL)
                        dst_blks = from_tensor(
                            window,
                            dt.uint16,
                            make_layout((1, CANDIDATE_TOPK_BLOCKS)),
                            offset=slot_base + blk_slot_offset + row * BLOCK_ROW_MAX_BYTES,
                        )
                        mem_copy(
                            dst_blks[0:1, 0:b_local],
                            b_ub[0:1, 0:b_local],
                            options=copy_options(l2_cache_ctl=_CACHE_NOTALLOC_KEEP),
                        )
                        vec_sync_pipe(PIPE.MTE3)
                    else:
                        # 1M path (>131K): local Top-2048 block reduction in single UB pass (b_local <= 16,384)
                        eff = dt.int32(0)
                        if row < live:
                            eff = max(dt.int32(0), min(dt.int32(pos[row]) + 1, size - live + dt.int32(row) + 1))
                        b_pad = ((b_local + 255) // 256) * 256
                        b_ub = Buffer(MemLoc.UB, dt.uint16, make_layout((MAX_LOCAL_BLOCKS,)))
                        btmp_ub = Buffer(MemLoc.UB, dt.uint16, make_layout((MAX_LOCAL_BLOCKS,)))
                        bflg_ub = Buffer(MemLoc.UB, dt.uint16, make_layout((MAX_LOCAL_BLOCKS,)))
                        bkeys_pub = Buffer(MemLoc.UB, dt.uint16, make_layout((CANDIDATE_TOPK_BLOCKS,)))
                        boffs_pub = Buffer(MemLoc.UB, dt.uint16, make_layout((CANDIDATE_TOPK_BLOCKS,)))
                        b_row = from_tensor(b_ub, dt.uint16, make_layout((1, MAX_LOCAL_BLOCKS)))
                        mem_copy(b_row[0:1, 0:b_local], local_block_scores[row : row + 1, 0:b_local])
                        vec_pipe_barrier(PIPE.ALL)
                        if b_pad > b_local:
                            with vf(mode="simt", thread=256):
                                tid = dt.int32(d.simt.thread_idx()[0])
                                p_idx = b_local + tid
                                if p_idx < b_pad:
                                    b_ub[p_idx] = dt.uint16(0)
                            vec_pipe_barrier(PIPE.ALL)
                        if (eff % 8) != dt.int32(0):
                            tail_blk = eff // 8
                            b_rank_start = t_start * TILE_BLOCKS
                            if tail_blk >= b_rank_start and tail_blk < b_rank_start + b_local:
                                b_ub[tail_blk - b_rank_start] = dt.uint16(65535)
                                vec_pipe_barrier(PIPE.ALL)
                        if b_local <= dt.int32(CANDIDATE_TOPK_BLOCKS):
                            with vf(mode="simt", thread=512):
                                tid = dt.int32(d.simt.thread_idx()[0])
                                for s in d.range_constexpr(CANDIDATE_TOPK_BLOCKS // 512):
                                    bi = s * 512 + tid
                                    if bi < b_local:
                                        bkeys_pub[bi] = b_ub[bi]
                                        boffs_pub[bi] = dt.uint16(bi)
                                    else:
                                        bkeys_pub[bi] = dt.uint16(0)
                                        boffs_pub[bi] = dt.uint16(65535)
                            vec_pipe_barrier(PIPE.ALL)
                        else:
                            _rank_and_sort_fast(b_ub, b_pad, CANDIDATE_TOPK_BLOCKS, btmp_ub, bflg_ub, boffs_pub)
                            with vf(mode="simt", thread=512):
                                tid = dt.int32(d.simt.thread_idx()[0])
                                for s in d.range_constexpr(CANDIDATE_TOPK_BLOCKS // 512):
                                    bi = s * 512 + tid
                                    bkeys_pub[bi] = b_ub[dt.int32(boffs_pub[bi])]
                            vec_pipe_barrier(PIPE.ALL)
                        blk_row_off = slot_base + blk_slot_offset + row * BLOCK_ROW_MAX_BYTES
                        dst_bk = from_tensor(window, dt.uint16, make_layout((CANDIDATE_TOPK_BLOCKS,)), offset=blk_row_off)
                        dst_bo = from_tensor(
                            window, dt.uint16, make_layout((CANDIDATE_TOPK_BLOCKS,)), offset=blk_row_off + BLOCK_KEYS_BYTES
                        )
                        mem_copy(dst_bk, bkeys_pub, options=copy_options(l2_cache_ctl=_CACHE_NOTALLOC_KEEP))
                        mem_copy(dst_bo, boffs_pub, options=copy_options(l2_cache_ctl=_CACHE_NOTALLOC_KEEP))
                        vec_sync_pipe(PIPE.MTE3)

                s_pub = BlockSync("all_vec_to_vec", flag_id=_SYNC_PUB_READY)
                s_pub.arrive(PIPE.MTE3)
                s_pub.wait(PIPE.S)

                # Phase 3: 1-Hop UB-Mem ARRIVE barrier (AIV 0)
                if aiv_id == 0:
                    peers0 = Buffer(MemLoc.UB, dt.uint64, make_layout((WORLD_SIZE,)))
                    mem_copy(from_tensor(peers0, dt.uint32, make_layout((2 * WORLD_SIZE,))), _peer_table(window))
                    _dma_to_scalar()
                    arrive_off = ARRIVE_OFFSET + slot * FLAG_ROW_BYTES
                    _publish_flag(peers0, rank_i64, arrive_off, epoch)
                    _poll_peers(window, rank_i64, arrive_off, (slot + 1) & (NUM_SLOTS - 1), epoch)

                vec_pipe_barrier(PIPE.ALL)
                s_arr = BlockSync("all_vec_to_vec", flag_id=_SYNC_ARRIVE_READY)
                s_arr.arrive(PIPE.MTE2)
                s_arr.wait(PIPE.MTE2)

                d.onchip_rewind(reset_sync_id=False)

                # Phase 4: Direct-to-UB Ring-Pull + Zero-Stall Global Token Top-512 & Block Top-2048 Merge
                if aiv_id < rows:
                    row = aiv_id
                    eff = dt.int32(0)
                    if row < live:
                        if d.const_expr(ratio == 2):
                            r_seen = (size * 2 + residual[0] - live + dt.int32(row) + 1) // 2
                            r_lim = max(dt.int32(0), min((dt.int32(pos[row]) + 1) // 2, size))
                            eff = max(dt.int32(0), min(r_seen, r_lim))
                        else:
                            r_seen = size - live + dt.int32(row) + 1
                            eff = max(dt.int32(0), min(dt.int32(pos[row]) + 1, r_seen))
                    out_ub = Buffer(MemLoc.UB, dt.int32, make_layout((1, TOKEN_TOPK)))
                    cnt_ub = Buffer(MemLoc.UB, dt.int32, make_layout((8,)))

                    if eff <= dt.int32(TOKEN_TOPK):
                        with vf(mode="simd"):
                            fm = reg.full_mask()
                            for i in d.range_constexpr(TOKEN_TOPK // 64):
                                col = reg.varange(i * 64, dt.int32)
                                reg.vstore(
                                    out_ub,
                                    i * 64,
                                    reg.vselect(col, reg.vdups(-1, dt.int32, mask=fm), cond_mask=reg.vlts(col, eff, mask=fm)),
                                    fm,
                                )
                            reg.vstore_first(cnt_ub, 0, reg.vdups(eff, dt.int32, mask=fm))
                            reg.vmem_bar("vst_vld")
                    else:
                        peers = Buffer(MemLoc.UB, dt.uint64, make_layout((WORLD_SIZE,)))
                        mem_copy(from_tensor(peers, dt.uint32, make_layout((2 * WORLD_SIZE,))), _peer_table(window))
                        _dma_to_scalar()

                        m_keys = Buffer(MemLoc.UB, dt.uint16, make_layout((MAX_MERGED_TOKENS,)))
                        m_offs = Buffer(MemLoc.UB, dt.int32, make_layout((MAX_MERGED_TOKENS,)))
                        m_keys_2d = from_tensor(m_keys, dt.uint16, make_layout((WORLD_SIZE, TOKEN_TOPK)))
                        m_offs_2d = from_tensor(m_offs, dt.int32, make_layout((WORLD_SIZE, TOKEN_TOPK)))
                        tmp_ub = Buffer(MemLoc.UB, dt.uint16, make_layout((MAX_MERGED_TOKENS,)))
                        flg_ub = Buffer(MemLoc.UB, dt.uint16, make_layout((MAX_MERGED_TOKENS,)))
                        win_ub = Buffer(MemLoc.UB, dt.uint16, make_layout((TOKEN_TOPK,)))

                        row_rel = slot_base + row * TOKEN_ROW_BYTES
                        for step in d.range_constexpr(WORLD_SIZE):
                            peer = (rank_i32 + step) % WORLD_SIZE
                            p_addr = dt.int64(peers[peer]) + row_rel
                            src_k = make_tensor(make_pointer(dt.uint16, p_addr, MemLoc.GM), make_layout((1, TOKEN_TOPK)))
                            src_o = make_tensor(
                                make_pointer(dt.int32, p_addr + TOKEN_KEYS_BYTES, MemLoc.GM), make_layout((1, TOKEN_TOPK))
                            )
                            mem_copy(
                                m_keys_2d[peer : peer + 1, 0:TOKEN_TOPK],
                                src_k,
                                options=copy_options(l2_cache_ctl=_CACHE_NOTALLOC_KEEP),
                            )
                            mem_copy(
                                m_offs_2d[peer : peer + 1, 0:TOKEN_TOPK],
                                src_o,
                                options=copy_options(l2_cache_ctl=_CACHE_NOTALLOC_KEEP),
                            )
                        vec_pipe_barrier(PIPE.ALL)

                        _rank_and_sort_fast(m_keys, dt.int32(MAX_MERGED_TOKENS), TOKEN_TOPK, tmp_ub, flg_ub, win_ub)
                        with vf(mode="simt", thread=TOKEN_TOPK):
                            tid = dt.int32(d.simt.thread_idx()[0])
                            slot_pos = dt.int32(win_ub[tid])
                            p_id = slot_pos // TOKEN_TOPK
                            p_tok_start = ((num_tiles * p_id) // 8) * 128
                            out_ub[0, tid] = p_tok_start + m_offs[slot_pos]
                        cnt_ub[0] = dt.int32(TOKEN_TOPK)
                        vec_pipe_barrier(PIPE.ALL)
                    mem_copy(out[row : row + 1, 0:TOKEN_TOPK], out_ub)
                    mem_copy(lens[row : row + 1,], cnt_ub[0:1,])

                elif d.const_expr(candidate_source) and aiv_id < 2 * rows:
                    row = aiv_id - rows
                    eff = dt.int32(0)
                    if row < live:
                        eff = max(dt.int32(0), min(dt.int32(pos[row]) + 1, size - live + dt.int32(row) + 1))
                    total_valid_blks = (eff + 7) // 8
                    cand_ub = Buffer(MemLoc.UB, dt.int32, make_layout((1, CANDIDATE_TOPK_BLOCKS)))
                    ctot_ub = Buffer(MemLoc.UB, dt.int32, make_layout((8,)))

                    if total_valid_blks <= dt.int32(CANDIDATE_TOPK_BLOCKS):
                        with vf(mode="simd"):
                            fm = reg.full_mask()
                            for i in d.range_constexpr(CANDIDATE_TOPK_BLOCKS // 64):
                                col = reg.varange(i * 64, dt.int32)
                                reg.vstore(
                                    cand_ub,
                                    i * 64,
                                    reg.vselect(
                                        col,
                                        reg.vdups(-1, dt.int32, mask=fm),
                                        cond_mask=reg.vlts(col, total_valid_blks, mask=fm),
                                    ),
                                    fm,
                                )
                            reg.vstore_first(ctot_ub, 0, reg.vdups(total_valid_blks, dt.int32, mask=fm))
                            reg.vmem_bar("vst_vld")
                    else:
                        peers = Buffer(MemLoc.UB, dt.uint64, make_layout((WORLD_SIZE,)))
                        mem_copy(from_tensor(peers, dt.uint32, make_layout((2 * WORLD_SIZE,))), _peer_table(window))
                        _dma_to_scalar()

                        b_total = num_tiles * TILE_BLOCKS
                        blk_rel = slot_base + blk_slot_offset + row * BLOCK_ROW_MAX_BYTES
                        if b_total <= dt.int32(16384):
                            b_pad = ((b_total + 255) // 256) * 256
                            mb_keys = Buffer(MemLoc.UB, dt.uint16, make_layout((MAX_MERGED_BLOCKS,)))
                            btmp_ub = Buffer(MemLoc.UB, dt.uint16, make_layout((MAX_MERGED_BLOCKS,)))
                            bflg_ub = Buffer(MemLoc.UB, dt.uint16, make_layout((MAX_MERGED_BLOCKS,)))
                            bwin_ub = Buffer(MemLoc.UB, dt.uint16, make_layout((CANDIDATE_TOPK_BLOCKS,)))
                            for step in d.range_constexpr(WORLD_SIZE):
                                peer = (rank_i32 + step) % WORLD_SIZE
                                p_ts = (num_tiles * peer) // 8
                                p_te = (num_tiles * (peer + 1)) // 8
                                b_start = p_ts * TILE_BLOCKS
                                b_cnt = (p_te - p_ts) * TILE_BLOCKS
                                p_addr = dt.int64(peers[peer]) + blk_rel
                                src_b = _gm_view_u16(p_addr, CANDIDATE_TOPK_BLOCKS)
                                mem_copy(
                                    mb_keys[b_start : b_start + b_cnt],
                                    src_b[:b_cnt],
                                    options=copy_options(l2_cache_ctl=_CACHE_NOTALLOC_KEEP),
                                )
                            vec_pipe_barrier(PIPE.ALL)
                            if b_pad > b_total:
                                with vf(mode="simt", thread=256):
                                    tid = dt.int32(d.simt.thread_idx()[0])
                                    p_idx = b_total + tid
                                    if p_idx < b_pad:
                                        mb_keys[p_idx] = dt.uint16(0)
                                vec_pipe_barrier(PIPE.ALL)
                            if (eff % 8) != dt.int32(0):
                                mb_keys[eff // 8] = dt.uint16(65535)
                                vec_pipe_barrier(PIPE.ALL)

                            _rank_and_sort_fast(mb_keys, b_pad, CANDIDATE_TOPK_BLOCKS, btmp_ub, bflg_ub, bwin_ub)
                            with vf(mode="simd"):
                                fm = reg.full_mask()
                                for i in d.range_constexpr(CANDIDATE_TOPK_BLOCKS // 64):
                                    b32 = reg.vreinterpret_lanes(
                                        reg.vload_unpack(bwin_ub, i * 64, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.int32
                                    )
                                    reg.vstore(cand_ub, i * 64, b32, fm)
                                reg.vstore_first(ctot_ub, 0, reg.vdups(CANDIDATE_TOPK_BLOCKS, dt.int32, mask=fm))
                                reg.vmem_bar("vst_vld")
                        else:
                            # 1M path (>131K): merge 8 x 2048 = 16,384 (keys, offs) from peers -> global Top-2048
                            m_b_len = WORLD_SIZE * CANDIDATE_TOPK_BLOCKS  # 16,384
                            mb_keys = Buffer(MemLoc.UB, dt.uint16, make_layout((m_b_len,)))
                            mb_offs = Buffer(MemLoc.UB, dt.uint16, make_layout((m_b_len,)))
                            mb_keys_2d = from_tensor(mb_keys, dt.uint16, make_layout((WORLD_SIZE, CANDIDATE_TOPK_BLOCKS)))
                            mb_offs_2d = from_tensor(mb_offs, dt.uint16, make_layout((WORLD_SIZE, CANDIDATE_TOPK_BLOCKS)))
                            btmp_ub = Buffer(MemLoc.UB, dt.uint16, make_layout((m_b_len,)))
                            bflg_ub = Buffer(MemLoc.UB, dt.uint16, make_layout((m_b_len,)))
                            bwin_ub = Buffer(MemLoc.UB, dt.uint16, make_layout((CANDIDATE_TOPK_BLOCKS,)))
                            for step in d.range_constexpr(WORLD_SIZE):
                                peer = (rank_i32 + step) % WORLD_SIZE
                                p_addr = dt.int64(peers[peer]) + blk_rel
                                src_bk = make_tensor(
                                    make_pointer(dt.uint16, p_addr, MemLoc.GM), make_layout((1, CANDIDATE_TOPK_BLOCKS))
                                )
                                src_bo = make_tensor(
                                    make_pointer(dt.uint16, p_addr + BLOCK_KEYS_BYTES, MemLoc.GM),
                                    make_layout((1, CANDIDATE_TOPK_BLOCKS)),
                                )
                                mem_copy(
                                    mb_keys_2d[peer : peer + 1, 0:CANDIDATE_TOPK_BLOCKS],
                                    src_bk,
                                    options=copy_options(l2_cache_ctl=_CACHE_NOTALLOC_KEEP),
                                )
                                mem_copy(
                                    mb_offs_2d[peer : peer + 1, 0:CANDIDATE_TOPK_BLOCKS],
                                    src_bo,
                                    options=copy_options(l2_cache_ctl=_CACHE_NOTALLOC_KEEP),
                                )
                            vec_pipe_barrier(PIPE.ALL)
                            _rank_and_sort_fast(mb_keys, dt.int32(m_b_len), CANDIDATE_TOPK_BLOCKS, btmp_ub, bflg_ub, bwin_ub)
                            with vf(mode="simt", thread=512):
                                tid = dt.int32(d.simt.thread_idx()[0])
                                for s in d.range_constexpr(CANDIDATE_TOPK_BLOCKS // 512):
                                    bi = s * 512 + tid
                                    slot_pos = dt.int32(bwin_ub[bi])
                                    p_id = slot_pos // CANDIDATE_TOPK_BLOCKS
                                    p_b_start = ((num_tiles * p_id) // 8) * TILE_BLOCKS
                                    cand_ub[0, bi] = p_b_start + dt.int32(mb_offs[slot_pos])
                            ctot_ub[0] = dt.int32(CANDIDATE_TOPK_BLOCKS)
                            vec_pipe_barrier(PIPE.ALL)

                    mem_copy(cand_out[row : row + 1, 0:CANDIDATE_TOPK_BLOCKS], cand_ub)
                    mem_copy(cand_lens[row : row + 1,], ctot_ub[0:1,])

                s_done = BlockSync("all_vec_to_vec", flag_id=_SYNC_DONE_READY)
                s_done.arrive(PIPE.MTE2)
                s_done.wait(PIPE.S)

                if aiv_id == 0:
                    peers_d = Buffer(MemLoc.UB, dt.uint64, make_layout((WORLD_SIZE,)))
                    mem_copy(from_tensor(peers_d, dt.uint32, make_layout((2 * WORLD_SIZE,))), _peer_table(window))
                    _dma_to_scalar()
                    _publish_flag(peers_d, rank_i64, DONE_OFFSET + slot * FLAG_ROW_BYTES, epoch)
                    scalar.vec_store_bypass(_counter(window).ptr(0), epoch + dt.uint64(1))
                    scalar.data_barrier(scope="gm")

    @kernel
    def _qli_cp8_kernel(
        q: Tensor,
        qs: Tensor,
        w: Tensor,
        k: Tensor,
        ks: Tensor,
        table: Tensor,
        pos: Tensor,
        cu: Tensor,
        used: Tensor,
        residual: Tensor,
        local_scores: Tensor,
        local_block_scores: Tensor,
        out: Tensor,
        lens: Tensor,
        cand_out: Tensor,
        cand_lens: Tensor,
        window: Tensor,
        rank_id: dt.uint64,
    ):
        _score_phase(q, qs, w, k, ks, table, pos, cu, used, residual, local_scores, local_block_scores, rank_id)
        cube_pipe_barrier(PIPE.ALL)
        vec_pipe_barrier(PIPE.ALL)
        d.onchip_rewind(reset_sync_id=False)
        _merge_phase(
            pos, cu, used, residual, local_scores, local_block_scores, out, lens, cand_out, cand_lens, window, rank_id
        )

    @host
    def run(
        q: Tensor,
        qs: Tensor,
        w: Tensor,
        k: Tensor,
        ks: Tensor,
        table: Tensor,
        pos: Tensor,
        cu: Tensor,
        used: Tensor,
        residual: Tensor,
        local_scores: Tensor,
        local_block_scores: Tensor,
        out: Tensor,
        lens: Tensor,
        cand_out: Tensor,
        cand_lens: Tensor,
        window: Tensor,
        rank_id: dt.uint64,
    ):
        _qli_cp8_kernel[blocks](
            q, qs, w, k, ks, table, pos, cu, used, residual, local_scores, local_block_scores,
            out, lens, cand_out, cand_lens, window, rank_id,
        )

    S = d.TensorSpec
    qli_pages = d.Dim("QLI_PAGES", min=1)
    qli_pitch = d.Dim("QLI_PITCH", min=1)
    qli_cap = d.Dim("QLI_CAP", min=1)
    local_tok_dim = d.Dim("LOCAL_TOK", min=16896)
    local_blk_dim = d.Dim("LOCAL_BLK", min=2048)
    specs = (
        S((rows * 32, 64), dt.uint8),
        S((rows * 32, 4), dt.uint8),
        S((rows, 32), dt.float32),
        S((qli_pages, 8192 // ratio), dt.uint8, stride=(qli_pitch, 1)),
        S((qli_pages, 512 // ratio), dt.uint8, stride=(qli_pitch, 1)),
        S((1, qli_cap), dt.int32),
        S((rows,), dt.int64 if pdtype == torch.int64 else dt.int32),
        S((2,), dt.int32),
        S((1,), dt.int32),
        S((1,), dt.int32),
        S((rows, local_tok_dim), dt.uint16),
        S((rows, local_blk_dim), dt.uint16),
        S((rows, TOKEN_TOPK), dt.int32),
        S((rows,), dt.int32),
        S((rows, CANDIDATE_TOPK_BLOCKS), dt.int32),
        S((rows,), dt.int32),
        S((WINDOW_BYTES,), dt.uint8),
        dt.uint64,
    )
    return d.compile(run, *specs)


def run_qli_cp8(
    q: torch.Tensor,
    scales: torch.Tensor,
    weight: torch.Tensor,
    key: torch.Tensor,
    key_scales: torch.Tensor,
    table: torch.Tensor,
    positions: torch.Tensor,
    cu: torch.Tensor,
    used: torch.Tensor,
    residual: torch.Tensor,
    workspace: QliCp8Workspace,
    out: torch.Tensor,
    lengths: torch.Tensor,
    *,
    ratio: int = 2,
    candidate_source: bool = False,
    cand_out: torch.Tensor | None = None,
    cand_lengths: torch.Tensor | None = None,
    ubmem_window: torch.Tensor | None = None,
    rank: int = 0,
    cp8_enabled: bool = True,
    cp8_threshold: int | None = None,
    score_ring_depth: int = 4,
    grid: CoreGrid | None = None,
) -> None:
    rows = positions.numel()
    if rows not in (6, 7):
        raise ValueError(f"QLI-CP8 expects 6 or 7 rows, got {rows}")
    if cp8_enabled and ubmem_window is None:
        raise ValueError("cp8_enabled=True requires a registered UbMemWindowContext window tensor")
    if candidate_source and (cand_out is None or cand_lengths is None):
        raise ValueError("candidate_source=True requires cand_out [rows, 2048] and cand_lengths [rows]")

    device = q.device
    if cand_out is None:
        cand_out = workspace.dummy_cand_out
    if cand_lengths is None:
        cand_lengths = workspace.dummy_cand_lengths
    if ubmem_window is None:
        ubmem_window = torch.empty((WINDOW_BYTES,), dtype=torch.uint8, device=device)

    active_grid = grid if grid is not None else stream_grid(torch.npu.current_stream())
    program = compile_qli_cp8(
        rows,
        key.shape[0],
        key.stride(0),
        table.shape[1],
        positions.dtype,
        ratio=ratio,
        candidate_source=candidate_source,
        cp8_enabled=cp8_enabled,
        cp8_threshold=cp8_threshold,
        score_ring_depth=score_ring_depth,
        grid=active_grid,
    )
    program(
        q.view(rows * 32, 64),
        scales.view(rows * 32, 4),
        weight,
        key.flatten(1),
        key_scales.flatten(1),
        table,
        positions,
        cu,
        used,
        residual,
        workspace.local_scores,
        workspace.local_block_scores,
        out,
        lengths.view(rows),
        cand_out.view(rows, CANDIDATE_TOPK_BLOCKS),
        cand_lengths.view(rows),
        ubmem_window,
        int(rank),
    )


def run_qli_cp8_for_layer(
    q: torch.Tensor,
    scales: torch.Tensor,
    weight: torch.Tensor,
    key: torch.Tensor,
    key_scales: torch.Tensor,
    table: torch.Tensor,
    positions: torch.Tensor,
    cu: torch.Tensor,
    used: torch.Tensor,
    residual: torch.Tensor | None,
    out: torch.Tensor,
    lengths: torch.Tensor,
    *,
    ratio: int,
    cand_out: torch.Tensor | None = None,
    cand_lengths: torch.Tensor | None = None,
    ubmem_window: torch.Tensor,
    rank: int,
) -> None:
    """High-level single-call entry for QLI-CP8 source layers (allocates scratch & checks pitches)."""
    if key.stride(0) != key_scales.stride(0):
        raise RuntimeError("QLI-CP8 requires equal cache plane pitches")
    max_seq_tokens = table.shape[1] * (64 if ratio == 2 else 128)
    per_rank_tokens = ((max_seq_tokens + WORLD_SIZE - 1) // WORLD_SIZE + 255) // 256 * 256
    work = allocate_qli_cp8_workspace(
        positions.numel(),
        q.device,
        max_local_tokens=min(MAX_LOCAL_TOKENS, max(16896, per_rank_tokens)),
    )
    run_qli_cp8(
        q,
        scales,
        weight,
        key,
        key_scales,
        table,
        positions,
        cu,
        used,
        residual if ratio == 2 and residual is not None else work.zero_residual,
        work,
        out,
        lengths,
        ratio=ratio,
        candidate_source=(ratio == 1),
        cand_out=cand_out if ratio == 1 else None,
        cand_lengths=cand_lengths if ratio == 1 else None,
        ubmem_window=ubmem_window,
        rank=rank,
    )
