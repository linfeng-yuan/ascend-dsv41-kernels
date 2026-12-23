# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See the upstream CANN software repository for the full text of the License.

"""TP8 AIV kernel. Peer addressing and fencing follow CANNBot-DSL MegaMoE peer_sync."""

from collections.abc import Callable
from typing import Any

import cannbotdsl as dsl
from cannbotdsl import PIPE, Constexpr, MemLoc, Tensor, comm, dtypes, host
from cannbotdsl.buffer import Buffer
from cannbotdsl.core.ir_transport import unwrap_operand
from cannbotdsl.core.scalar_conversion import _int64_result
from cannbotdsl.lang.constexpr import range_constexpr
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.kernel import kernel
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops import reg, scalar
from cannbotdsl.ops.arch import get_block_idx, get_system_cycle
from cannbotdsl.ops.memcpy import copy_options, mem_copy
from cannbotdsl.ops.sync import global_sync_all, vec_sync_notify, vec_sync_pipe, vec_sync_wait
from cannbotdsl.tensor import from_tensor, make_layout, make_pointer, make_tensor

from .config import (
    AIV_BLOCKS,
    ARRIVE_OFFSET,
    BF16_BYTES,
    CACHE_LINE_BYTES,
    DATA_OFFSET,
    DMA_ELEMENTS,
    DONE_OFFSET,
    EPOCH_OFFSET,
    FLAG_ROW_BYTES,
    GATHER_AIVS_PER_PEER,
    GATHER_SLICE_ELEMENTS,
    LARGE_AG_AIV_BLOCKS,
    LARGE_AG_DMA_ELEMENTS,
    LARGE_AG_GRIDS,
    LARGE_AG_MAX_AIV_COL_ELEMS,
    LARGE_AG_MAX_LOCAL_NUMEL,
    MAX_GATHER_LOCAL_NUMEL,
    MAX_NUMEL,
    NUM_SLOTS,
    OWNER_MEMORY_INDEX,
    PEER_TABLE_OFFSET,
    PMSG_LL_PER_RANK_BYTES,
    SLICE_ELEMENTS,
    SLOT_BYTES,
    WINDOW_BYTES,
    WORLD_SIZE,
    gather_slice_bounds,
    slice_bounds,
    slot_index,
)

try:
    from cannbotdsl._mlir.dialects import cannbotir
except ImportError:
    from cannbotdsl._mlir.dialects import cannir as cannbotir

CACHE_NOTALLOC_KEEP = 4
DMA_EVENT_ID = 5
POLL_PAUSE_CYCLES = 8
FP32_LANES = 64
LINE_WORDS = CACHE_LINE_BYTES // 8
ROW_WORDS = WORLD_SIZE * LINE_WORDS


def tensor_address(tensor: Tensor) -> dtypes.uint64:
    """Extract the GM base address of a DSL tensor during tracing."""
    pointer = cannbotir.extract_pointer(unwrap_operand(tensor))
    return dtypes.uint64(_int64_result(cannbotir.ExtractAddressOp(pointer).res))


@jit
def _gm_view(address, count: Constexpr[int], dtype: Constexpr):
    return make_tensor(make_pointer(dtype, address, MemLoc.GM), make_layout((count,)))


@jit
def _scalar_to_dma():
    scalar.data_barrier()
    vec_sync_notify(PIPE.S, PIPE.MTE2, DMA_EVENT_ID)
    vec_sync_wait(PIPE.S, PIPE.MTE2, DMA_EVENT_ID)


@jit
def _dma_to_scalar():
    vec_sync_notify(PIPE.MTE2, PIPE.S, DMA_EVENT_ID)
    vec_sync_wait(PIPE.MTE2, PIPE.S, DMA_EVENT_ID)
    scalar.data_barrier(scope="ub")


@jit
def _peer_table(window):
    # 0.8.2 lacks uint64 mem_copy. Transfer the same bytes in pairs of
    # uint32 words. Scalar accesses to addresses and epochs stay uint64.
    return from_tensor(window, dtypes.uint32, make_layout((2 * WORLD_SIZE,)), offset=PEER_TABLE_OFFSET)


@jit
def _counter(window):
    return from_tensor(window, dtypes.uint64, make_layout((1,)), offset=EPOCH_OFFSET)


@kernel
def _initialize_peer_table_kernel(
    window: Tensor, island: comm.UbMemConnection, cross: comm.UbMemConnection, rank: dtypes.uint64
):
    peers = Buffer(MemLoc.UB, dtypes.uint64, make_layout((WORLD_SIZE,)))
    for index in range(island.get_peer_count()):
        peer = island.get_peer(index)
        peers[peer.get_rank_id()] = peer.get_mapped_addr(OWNER_MEMORY_INDEX)
    for index in range(cross.get_peer_count()):
        peer = cross.get_peer(index)
        peers[peer.get_rank_id()] = peer.get_mapped_addr(OWNER_MEMORY_INDEX)
    peers[rank] = tensor_address(window)
    scalar.data_barrier(scope="ub")
    vec_sync_notify(PIPE.S, PIPE.MTE3, DMA_EVENT_ID)
    vec_sync_wait(PIPE.S, PIPE.MTE3, DMA_EVENT_ID)
    mem_copy(_peer_table(window), from_tensor(peers, dtypes.uint32, make_layout((2 * WORLD_SIZE,))))
    vec_sync_pipe(PIPE.MTE3)
    flags = from_tensor(window, dtypes.uint64, make_layout((2 * NUM_SLOTS * ROW_WORDS,)), offset=ARRIVE_OFFSET)
    for line in range(2 * NUM_SLOTS * WORLD_SIZE):
        scalar.vec_store_bypass(flags.ptr(line * LINE_WORDS), dtypes.uint64(0))
    scalar.vec_store_bypass(_counter(window).ptr(0), dtypes.uint64(1))
    scalar.data_barrier(scope="gm")


@host
def initialize_peer_table(
    window: Tensor, island: comm.UbMemConnection, cross: comm.UbMemConnection, rank: dtypes.uint64
):
    """Publish the eight peer addresses and seed the window epoch before first use."""
    _initialize_peer_table_kernel[1](window, island, cross, rank)


@jit
def _publish(peers, rank, row_offset, epoch):
    for peer in range_constexpr(WORLD_SIZE):
        if rank != peer:
            address = dtypes.int64(peers[peer]) + row_offset + rank * CACHE_LINE_BYTES
            scalar.vec_store_bypass(_gm_view(address, 1, dtypes.uint64).ptr(0), epoch)
    scalar.data_barrier(scope="gm")


@jit
def _poll_peers(window, rank, arrive_offset, next_slot, epoch, pause: Constexpr[int]):
    """Acquire this payload and permission to write the *next* slot in a single poll."""
    arrive = from_tensor(window, dtypes.uint32, make_layout((2 * ROW_WORDS,)), offset=arrive_offset)
    done = from_tensor(
        window, dtypes.uint32, make_layout((2 * ROW_WORDS,)), offset=DONE_OFFSET + next_slot * FLAG_ROW_BYTES
    )
    arrivals = Buffer(MemLoc.UB, dtypes.uint64, make_layout((ROW_WORDS,)))
    releases = Buffer(MemLoc.UB, dtypes.uint64, make_layout((ROW_WORDS,)))
    arrive_dma = from_tensor(arrivals, dtypes.uint32, make_layout((2 * ROW_WORDS,)))
    done_dma = from_tensor(releases, dtypes.uint32, make_layout((2 * ROW_WORDS,)))
    # The next kernel cannot start before this one completes on the same stream.
    # Epochs 1..8 have fresh slots. At epoch 8 we first require done[1] >= 1.
    previous = dtypes.uint64(0)
    if epoch >= dtypes.uint64(NUM_SLOTS):
        previous = epoch - dtypes.uint64(NUM_SLOTS - 1)
    ready = dtypes.int32(0)
    while ready == 0:
        _scalar_to_dma()
        # A scalar barrier alone does not invalidate D-cache. Re-fetch both
        # local inboxes via MTE2 without allocating or consulting L2.
        mem_copy(arrive_dma, arrive, options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP))
        mem_copy(done_dma, done, options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP))
        _dma_to_scalar()
        ready = dtypes.int32(1)
        for peer in range_constexpr(WORLD_SIZE):
            if rank != peer:
                if arrivals[peer * LINE_WORDS] < epoch or releases[peer * LINE_WORDS] < previous:
                    ready = dtypes.int32(0)
        if ready == 0:
            until = get_system_cycle() + pause
            while get_system_cycle() < until:
                pass
    _scalar_to_dma()


@jit
def _sum_rows(rows, result, count):
    # Each UB row is padded to a full vector. The final DMA only stores count
    # lanes, including for 16/32/48-element tails. Use the same order on all ranks.
    with vf(mode="simd"):
        mask = reg.full_mask()
        for col in range(0, count, FP32_LANES):
            total = reg.vcast(
                reg.vload_unpack(rows, col, unpack_mode=reg.UnpackMode.B16_TO_B32), dtypes.float32, mask=mask
            )
            for peer in range_constexpr(1, WORLD_SIZE):
                part = reg.vload_unpack(rows, peer * SLICE_ELEMENTS + col, unpack_mode=reg.UnpackMode.B16_TO_B32)
                total = reg.vadd(total, reg.vcast(part, dtypes.float32, mask=mask), mask=mask)
            rounded = reg.vcast(total, dtypes.bfloat16, mask=mask)
            reg.vstore_pack(result, col, rounded, mask, pack_mode=reg.PackMode.B32_TO_B16)


# 0.8.2 defaults to ordinary scheduling. Grid barriers require batch
# scheduling so that all participants can be resident together.
@kernel(schedmode=1)
def _all_reduce_kernel(source: Tensor, output: Tensor, window: Tensor, rank_id: dtypes.uint64, pause: Constexpr[int]):
    # Pure vector launch. Each block is one AIV. Idle blocks still participate
    # in all three barriers, and each reads the same epoch before the first one.
    block = get_block_idx()
    rank = dtypes.int64(rank_id)
    epoch = scalar.load_bypass(_counter(window).ptr(0))
    slot = slot_index(dtypes.int64(epoch))
    start, end = slice_bounds(dtypes.int64(source.shape[0]), block)
    count = end - start
    offset = DATA_OFFSET + slot * SLOT_BYTES + start * BF16_BYTES
    peers = Buffer(MemLoc.UB, dtypes.uint64, make_layout((WORLD_SIZE,)))
    result = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((SLICE_ELEMENTS,)))
    rows = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((WORLD_SIZE * SLICE_ELEMENTS,)))
    mem_copy(from_tensor(peers, dtypes.uint32, make_layout((2 * WORLD_SIZE,))), _peer_table(window))
    if count > 0:
        local = from_tensor(window, dtypes.bfloat16, make_layout((SLICE_ELEMENTS,)), offset=offset)
        mem_copy(result[:count], source[start:end])
        mem_copy(local[:count], result[:count], options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP))
        vec_sync_pipe(PIPE.MTE3)
    _dma_to_scalar()
    global_sync_all()

    if block == 0:
        arrive_offset = ARRIVE_OFFSET + slot * FLAG_ROW_BYTES
        _publish(peers, rank, arrive_offset, epoch)
        _poll_peers(window, rank, arrive_offset, slot_index(slot + 1), epoch, pause)
    global_sync_all()

    if count > 0:
        for peer in range_constexpr(WORLD_SIZE):
            remote = _gm_view(dtypes.int64(peers[peer]) + offset, SLICE_ELEMENTS, dtypes.bfloat16)
            row = from_tensor(
                rows, dtypes.bfloat16, make_layout((SLICE_ELEMENTS,)), offset=peer * SLICE_ELEMENTS * BF16_BYTES
            )
            mem_copy(row[:count], remote[:count], options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP))
        _sum_rows(rows, result, count)
        mem_copy(output[start:end], result[:count])
        vec_sync_pipe(PIPE.MTE3)
    global_sync_all()
    if block == 0:
        _publish(peers, rank, DONE_OFFSET + slot * FLAG_ROW_BYTES, epoch)
        scalar.vec_store_bypass(_counter(window).ptr(0), epoch + dtypes.uint64(1))
        scalar.data_barrier(scope="gm")


@host
def _all_reduce(source: Tensor, output: Tensor, window: Tensor, rank: dtypes.uint64, pause: Constexpr[int]):
    _all_reduce_kernel[AIV_BLOCKS](source, output, window, rank, pause)


def compile_all_reduce(*, poll_pause_cycles: int = POLL_PAUSE_CYCLES) -> Callable[..., Any]:
    """Compile the TP8 BF16 collective with a fixed device polling interval."""
    if poll_pause_cycles == POLL_PAUSE_CYCLES:
        from .._internal import ascendc

        aot = ascendc.program("ubmem_all_reduce")
        if aot is not None:
            return aot
    length = dsl.Dim("numel", min=DMA_ELEMENTS, max=MAX_NUMEL, multiple_of=DMA_ELEMENTS)
    data = dsl.TensorSpec((length,), dtypes.bfloat16)
    return dsl.compile(
        _all_reduce, data, data, dsl.TensorSpec((WINDOW_BYTES,), dtypes.uint8), dtypes.uint64, pause=poll_pause_cycles
    )


@kernel(schedmode=1)
def _all_gather_kernel(source: Tensor, output: Tensor, window: Tensor, rank_id: dtypes.uint64, pause: Constexpr[int]):
    # Pure vector 1-hop TP8 AllGather sharing the UbMem window & epoch ring.
    # Phase 1: 40 AIVs publish this rank's local slice [0:local_numel] into window[slot].
    # Phase 3: 8 groups x 5 AIVs pull all 8 peers simultaneously (1 peer per AIV, zero FP32 math).
    block = get_block_idx()
    rank = dtypes.int64(rank_id)
    local_numel = dtypes.int64(source.shape[0])
    epoch = scalar.load_bypass(_counter(window).ptr(0))
    slot = slot_index(dtypes.int64(epoch))
    slot_base = DATA_OFFSET + slot * SLOT_BYTES
    peers = Buffer(MemLoc.UB, dtypes.uint64, make_layout((WORLD_SIZE,)))
    ub_buf = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((GATHER_SLICE_ELEMENTS,)))
    mem_copy(from_tensor(peers, dtypes.uint32, make_layout((2 * WORLD_SIZE,))), _peer_table(window))

    w_start, w_end = slice_bounds(local_numel, block)
    w_count = w_end - w_start
    if w_count > 0:
        local = from_tensor(
            window, dtypes.bfloat16, make_layout((GATHER_SLICE_ELEMENTS,)), offset=slot_base + w_start * BF16_BYTES
        )
        mem_copy(ub_buf[:w_count], source[w_start:w_end])
        mem_copy(local[:w_count], ub_buf[:w_count], options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP))
        vec_sync_pipe(PIPE.MTE3)
    _dma_to_scalar()
    global_sync_all()

    if block == 0:
        arrive_offset = ARRIVE_OFFSET + slot * FLAG_ROW_BYTES
        _publish(peers, rank, arrive_offset, epoch)
        _poll_peers(window, rank, arrive_offset, slot_index(slot + 1), epoch, pause)
    global_sync_all()

    peer = block // GATHER_AIVS_PER_PEER
    sub = block % GATHER_AIVS_PER_PEER
    p_start, p_end = gather_slice_bounds(local_numel, sub)
    p_count = p_end - p_start
    if p_count > 0:
        remote_addr = dtypes.int64(peers[peer]) + slot_base + p_start * BF16_BYTES
        remote = _gm_view(remote_addr, GATHER_SLICE_ELEMENTS, dtypes.bfloat16)
        mem_copy(ub_buf[:p_count], remote[:p_count], options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP))
        out_start = peer * local_numel + p_start
        mem_copy(output[out_start : out_start + p_count], ub_buf[:p_count])
        vec_sync_pipe(PIPE.MTE3)
    global_sync_all()
    if block == 0:
        _publish(peers, rank, DONE_OFFSET + slot * FLAG_ROW_BYTES, epoch)
        scalar.vec_store_bypass(_counter(window).ptr(0), epoch + dtypes.uint64(1))
        scalar.data_barrier(scope="gm")


@host
def _all_gather(source: Tensor, output: Tensor, window: Tensor, rank: dtypes.uint64, pause: Constexpr[int]):
    _all_gather_kernel[AIV_BLOCKS](source, output, window, rank, pause)


def compile_all_gather(*, poll_pause_cycles: int = POLL_PAUSE_CYCLES) -> Callable[..., Any]:
    """Compile the TP8 BF16 collective with a fixed device polling interval."""
    if poll_pause_cycles == POLL_PAUSE_CYCLES:
        from .._internal import ascendc

        aot = ascendc.program("ubmem_all_gather")
        if aot is not None:
            return aot
    local_len = dsl.Dim("local_numel", min=DMA_ELEMENTS, max=MAX_GATHER_LOCAL_NUMEL, multiple_of=DMA_ELEMENTS)
    out_len = dsl.Dim("out_numel", min=WORLD_SIZE * DMA_ELEMENTS, max=MAX_NUMEL, multiple_of=WORLD_SIZE * DMA_ELEMENTS)
    return dsl.compile(
        _all_gather,
        dsl.TensorSpec((local_len,), dtypes.bfloat16),
        dsl.TensorSpec((out_len,), dtypes.bfloat16),
        dsl.TensorSpec((WINDOW_BYTES,), dtypes.uint8),
        dtypes.uint64,
        pause=poll_pause_cycles,
    )


@kernel(schedmode=1)
def _large_ag_2d_kernel(
    source: Tensor,
    output: Tensor,
    window: Tensor,
    rank_id: dtypes.uint64,
    rows: dtypes.int64,
    cols: dtypes.int64,
    strided: Constexpr[bool],
    published: Constexpr[bool],
    pause: Constexpr[int],
    blocks: Constexpr[int],
):
    """2D-Direct Ring-Pull AllGather: [T, C] -> [T, WORLD_SIZE * C] (zero permute)."""
    workers = blocks // WORLD_SIZE
    block = dtypes.int64(get_block_idx())
    rank = dtypes.int64(rank_id)
    total_cols = cols * WORLD_SIZE
    local_numel = rows * cols

    epoch = scalar.load_bypass(_counter(window).ptr(0))
    slot = slot_index(dtypes.int64(epoch))
    slot_base = DATA_OFFSET + slot * SLOT_BYTES

    peers = Buffer(MemLoc.UB, dtypes.uint64, make_layout((WORLD_SIZE,)))
    ub0 = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((LARGE_AG_MAX_AIV_COL_ELEMS,)))
    ub1 = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((LARGE_AG_MAX_AIV_COL_ELEMS,)))
    mem_copy(from_tensor(peers, dtypes.uint32, make_layout((2 * WORLD_SIZE,))), _peer_table(window))

    # A preceding vocabulary kernel on this stream can publish the entire
    # shard directly. The epoch, peer handshake and DONE fence are unchanged.
    if not dsl.const_expr(published):
        # Phase 1: All AIVs publish flat local slice into window[slot].
        tot_chunks = local_numel // LARGE_AG_DMA_ELEMENTS
        w_s = (block * tot_chunks // blocks) * LARGE_AG_DMA_ELEMENTS
        w_e = ((block + 1) * tot_chunks // blocks) * LARGE_AG_DMA_ELEMENTS
        if w_e > w_s:
            off = w_s
            while off < w_e:
                rem = w_e - off
                c = rem if rem < LARGE_AG_MAX_AIV_COL_ELEMS else dtypes.int64(LARGE_AG_MAX_AIV_COL_ELEMS)
                loc_dst = from_tensor(
                    window,
                    dtypes.bfloat16,
                    make_layout((LARGE_AG_MAX_AIV_COL_ELEMS,)),
                    offset=slot_base + off * BF16_BYTES,
                )
                mem_copy(ub0[:c], source[off : off + c])
                mem_copy(loc_dst[:c], ub0[:c], options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP))
                vec_sync_pipe(PIPE.MTE3)
                off = off + c
        _dma_to_scalar()
        global_sync_all()

    # Phase 2: 1-hop ARRIVE barrier.
    if block == 0:
        arrive_offset = ARRIVE_OFFSET + slot * FLAG_ROW_BYTES
        _publish(peers, rank, arrive_offset, epoch)
        _poll_peers(window, rank, arrive_offset, slot_index(slot + 1), epoch, pause)
    global_sync_all()

    # Phase 3: Ring-shifted 2D-direct pull -> output[t, peer * cols + c_s : peer * cols + c_e].
    peer_grp = block // workers
    sub = block % workers
    peer = (rank + peer_grp) % WORLD_SIZE
    col_chunks = cols // LARGE_AG_DMA_ELEMENTS
    c_s = (sub * col_chunks // workers) * LARGE_AG_DMA_ELEMENTS
    c_e = ((sub + 1) * col_chunks // workers) * LARGE_AG_DMA_ELEMENTS
    c_cnt = c_e - c_s
    peer_base = dtypes.int64(peers[peer]) + slot_base

    if c_cnt > 0:
        if dsl.const_expr(strided):
            # One 2-D read and one 2-D write per rank stripe. The caller caps
            # the source at 8 rows, or 12 rows for the two-table lookup.
            tile = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((12 * LARGE_AG_MAX_AIV_COL_ELEMS,)))
            src = make_tensor(
                make_pointer(dtypes.bfloat16, peer_base + c_s * BF16_BYTES, MemLoc.GM),
                make_layout((rows, c_cnt), stride=(cols, 1)),
            )
            buf = from_tensor(tile, dtypes.bfloat16, make_layout((rows, c_cnt)))
            dst = from_tensor(
                output,
                dtypes.bfloat16,
                make_layout((rows, c_cnt), stride=(total_cols, 1)),
                offset=(peer * cols + c_s) * BF16_BYTES,
            )
            mem_copy(buf, src, options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP))
            mem_copy(dst, buf)
        else:
            for t in range(rows):
                src_off = (t * cols + c_s) * BF16_BYTES
                dst_off = t * total_cols + peer * cols + c_s
                remote = _gm_view(peer_base + src_off, LARGE_AG_MAX_AIV_COL_ELEMS, dtypes.bfloat16)
                if (t & 1) == 0:
                    mem_copy(ub0[:c_cnt], remote[:c_cnt], options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP))
                    mem_copy(output[dst_off : dst_off + c_cnt], ub0[:c_cnt])
                else:
                    mem_copy(ub1[:c_cnt], remote[:c_cnt], options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP))
                    mem_copy(output[dst_off : dst_off + c_cnt], ub1[:c_cnt])
        vec_sync_pipe(PIPE.MTE3)

    global_sync_all()
    if block == 0:
        _publish(peers, rank, DONE_OFFSET + slot * FLAG_ROW_BYTES, epoch)
        scalar.vec_store_bypass(_counter(window).ptr(0), epoch + dtypes.uint64(1))
        scalar.data_barrier(scope="gm")


@host
def _large_ag_2d(
    source: Tensor,
    output: Tensor,
    window: Tensor,
    rank: dtypes.uint64,
    rows: dtypes.int64,
    cols: dtypes.int64,
    pause: Constexpr[int],
    blocks: Constexpr[int],
):
    _large_ag_2d_kernel[blocks](source, output, window, rank, rows, cols, False, False, pause, blocks)


@host
def _r18_ag_2d(
    source: Tensor,
    output: Tensor,
    window: Tensor,
    rank: dtypes.uint64,
    rows: dtypes.int64,
    cols: dtypes.int64,
    pause: Constexpr[int],
    blocks: Constexpr[int],
):
    _large_ag_2d_kernel[blocks](source, output, window, rank, rows, cols, True, False, pause, blocks)


def compile_large_all_gather_2d(
    *, strided: bool = False, poll_pause_cycles: int = POLL_PAUSE_CYCLES, blocks: int = LARGE_AG_AIV_BLOCKS
) -> Callable[..., Any]:
    """Compile rank-interleaved BF16 gather over contiguous 32-column tiles."""
    if blocks not in LARGE_AG_GRIDS:
        raise ValueError(f"Unsupported AllGather grid {blocks}")
    if poll_pause_cycles == POLL_PAUSE_CYCLES:
        from .._internal import ascendc

        aot = ascendc.program(f"ubmem_{'r18' if strided else 'large'}_ag_2d_b{blocks}")
        if aot is not None:
            return aot
    src_len = dsl.Dim(
        "src_numel", min=LARGE_AG_DMA_ELEMENTS, max=LARGE_AG_MAX_LOCAL_NUMEL, multiple_of=LARGE_AG_DMA_ELEMENTS
    )
    out_len = dsl.Dim(
        "out_numel",
        min=WORLD_SIZE * LARGE_AG_DMA_ELEMENTS,
        max=WORLD_SIZE * LARGE_AG_MAX_LOCAL_NUMEL,
        multiple_of=WORLD_SIZE * LARGE_AG_DMA_ELEMENTS,
    )
    return dsl.compile(
        _r18_ag_2d if strided else _large_ag_2d,
        dsl.TensorSpec((src_len,), dtypes.bfloat16),
        dsl.TensorSpec((out_len,), dtypes.bfloat16),
        dsl.TensorSpec((WINDOW_BYTES,), dtypes.uint8),
        dtypes.uint64,
        dtypes.int64,
        dtypes.int64,
        pause=poll_pause_cycles,
        blocks=blocks,
    )


@kernel(schedmode=1)
def _zb_ag_2d_kernel(
    source: Tensor,
    output: Tensor,
    window: Tensor,
    rank_id: dtypes.uint64,
    rows: dtypes.int64,
    cols: dtypes.int64,
    pause: Constexpr[int],
    blocks: Constexpr[int],
):
    """OPT-46: 1-Hop Zero-Barrier Direct-UB Push (LL_SAFE) 2D AllGather.

    Eliminates local source->window staging, local-rank window roundtrip, ARRIVE RTT,
    and 2 of 3 global_sync_all() barriers. Fits inside existing PMSG_LL_PER_RANK_BYTES (64 KB/rank).
    """
    workers = blocks // WORLD_SIZE
    block = dtypes.int64(get_block_idx())
    rank = dtypes.int64(rank_id)
    total_cols = cols * WORLD_SIZE

    epoch = scalar.load_bypass(_counter(window).ptr(0))
    slot = slot_index(dtypes.int64(epoch))
    slot_base = DATA_OFFSET + slot * SLOT_BYTES
    ll_tok = (dtypes.uint64(0x5A3CE719) << 32) | (epoch & dtypes.uint64(0xFFFFFFFF))
    sub_stride = (PMSG_LL_PER_RANK_BYTES // workers // CACHE_LINE_BYTES) * CACHE_LINE_BYTES
    flag_off = sub_stride - CACHE_LINE_BYTES

    peers = Buffer(MemLoc.UB, dtypes.uint64, make_layout((WORLD_SIZE,)))
    mem_copy(from_tensor(peers, dtypes.uint32, make_layout((2 * WORLD_SIZE,))), _peer_table(window))
    _dma_to_scalar()

    peer_grp = block // workers
    sub = block % workers
    peer = (rank + peer_grp) % WORLD_SIZE
    col_chunks = cols // LARGE_AG_DMA_ELEMENTS
    c_s = (sub * col_chunks // workers) * LARGE_AG_DMA_ELEMENTS
    c_e = ((sub + 1) * col_chunks // workers) * LARGE_AG_DMA_ELEMENTS
    c_cnt = c_e - c_s
    slice_elems = rows * c_cnt

    if c_cnt > 0:
        tile = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((sub_stride // BF16_BYTES,)))
        src_2d = from_tensor(
            source, dtypes.bfloat16, make_layout((rows, c_cnt), stride=(cols, 1)), offset=c_s * BF16_BYTES
        )
        buf_2d = from_tensor(tile, dtypes.bfloat16, make_layout((rows, c_cnt)))
        buf_flat = from_tensor(tile, dtypes.bfloat16, make_layout((slice_elems,)))
        mem_copy(buf_2d, src_2d)
        if peer == rank:
            dst_local = from_tensor(
                output,
                dtypes.bfloat16,
                make_layout((rows, c_cnt), stride=(total_cols, 1)),
                offset=(rank * cols + c_s) * BF16_BYTES,
            )
            mem_copy(dst_local, buf_2d)
            vec_sync_pipe(PIPE.MTE3)
        else:
            # 1-Hop Direct-UB Push to peer's inbox + hardware-ordered LL_SAFE flag
            remote_sub_addr = dtypes.int64(peers[peer]) + slot_base + rank * PMSG_LL_PER_RANK_BYTES + sub * sub_stride
            remote_dst = make_tensor(
                make_pointer(dtypes.bfloat16, remote_sub_addr, MemLoc.GM), make_layout((slice_elems,))
            )
            mem_copy(remote_dst, buf_flat, options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP))
            vec_sync_pipe(PIPE.MTE3)
            vec_sync_notify(PIPE.MTE3, PIPE.S, 2)
            vec_sync_wait(PIPE.MTE3, PIPE.S, 2)
            scalar.vec_store_bypass(
                make_tensor(make_pointer(dtypes.uint64, remote_sub_addr + flag_off, MemLoc.GM), make_layout((1,))).ptr(
                    0
                ),
                ll_tok,
            )
            scalar.data_barrier(scope="gm")

            # Zero-Barrier direct poll on peer's pushed sub-stripe -> 2D write to output
            local_sub_off = slot_base + peer * PMSG_LL_PER_RANK_BYTES + sub * sub_stride
            ap = from_tensor(window, dtypes.uint64, make_layout((1,)), offset=local_sub_off + flag_off).ptr(0)
            rdy = dtypes.int32(0)
            while rdy == 0:
                if scalar.load_bypass(ap) == ll_tok:
                    rdy = dtypes.int32(1)
                else:
                    until = get_system_cycle() + pause
                    while get_system_cycle() < until:
                        pass
            scalar.data_barrier()
            vec_sync_notify(PIPE.S, PIPE.MTE2, 1)
            vec_sync_wait(PIPE.S, PIPE.MTE2, 1)
            local_src = from_tensor(window, dtypes.bfloat16, make_layout((slice_elems,)), offset=local_sub_off)
            mem_copy(buf_flat, local_src, options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP))
            dst_2d = from_tensor(
                output,
                dtypes.bfloat16,
                make_layout((rows, c_cnt), stride=(total_cols, 1)),
                offset=(peer * cols + c_s) * BF16_BYTES,
            )
            mem_copy(dst_2d, buf_2d)
            vec_sync_pipe(PIPE.MTE3)

    # Preserve next-slot DONE release check on 1 AIV per peer for 100% shared-window compatibility
    if sub == 0 and peer != rank:
        previous = dtypes.uint64(0)
        if epoch >= dtypes.uint64(NUM_SLOTS):
            previous = epoch - dtypes.uint64(NUM_SLOTS - 1)
        rel_off = DONE_OFFSET + slot_index(slot + 1) * FLAG_ROW_BYTES + peer * CACHE_LINE_BYTES
        rel_p = from_tensor(window, dtypes.uint64, make_layout((1,)), offset=rel_off).ptr(0)
        rdy2 = dtypes.int32(0)
        while rdy2 == 0:
            if scalar.load_bypass(rel_p) >= previous:
                rdy2 = dtypes.int32(1)
            else:
                until = get_system_cycle() + pause
                while get_system_cycle() < until:
                    pass

    global_sync_all()
    if sub == 0 and peer != rank:
        d_addr = dtypes.int64(peers[peer]) + DONE_OFFSET + slot * FLAG_ROW_BYTES + rank * CACHE_LINE_BYTES
        scalar.vec_store_bypass(
            make_tensor(make_pointer(dtypes.uint64, d_addr, MemLoc.GM), make_layout((1,))).ptr(0), epoch
        )
        scalar.data_barrier(scope="gm")
    if block == 0:
        scalar.vec_store_bypass(_counter(window).ptr(0), epoch + dtypes.uint64(1))
        scalar.data_barrier(scope="gm")


@host
def _zb_ag_2d(
    source: Tensor,
    output: Tensor,
    window: Tensor,
    rank: dtypes.uint64,
    rows: dtypes.int64,
    cols: dtypes.int64,
    pause: Constexpr[int],
    blocks: Constexpr[int],
):
    _zb_ag_2d_kernel[blocks](source, output, window, rank, rows, cols, pause, blocks)


def compile_zb_all_gather_2d(
    *, poll_pause_cycles: int = POLL_PAUSE_CYCLES, blocks: int = LARGE_AG_AIV_BLOCKS
) -> Callable[..., Any]:
    """Compile the TP8 BF16 collective with a fixed device polling interval."""
    if blocks not in LARGE_AG_GRIDS:
        raise ValueError(f"Unsupported AllGather grid {blocks}")
    if poll_pause_cycles == POLL_PAUSE_CYCLES:
        from .._internal import ascendc

        aot = ascendc.program(f"ubmem_zb_ag_2d_b{blocks}")
        if aot is not None:
            return aot
    src_len = dsl.Dim(
        "src_numel", min=LARGE_AG_DMA_ELEMENTS, max=LARGE_AG_MAX_LOCAL_NUMEL, multiple_of=LARGE_AG_DMA_ELEMENTS
    )
    out_len = dsl.Dim(
        "out_numel",
        min=WORLD_SIZE * LARGE_AG_DMA_ELEMENTS,
        max=WORLD_SIZE * LARGE_AG_MAX_LOCAL_NUMEL,
        multiple_of=WORLD_SIZE * LARGE_AG_DMA_ELEMENTS,
    )
    return dsl.compile(
        _zb_ag_2d,
        dsl.TensorSpec((src_len,), dtypes.bfloat16),
        dsl.TensorSpec((out_len,), dtypes.bfloat16),
        dsl.TensorSpec((WINDOW_BYTES,), dtypes.uint8),
        dtypes.uint64,
        dtypes.int64,
        dtypes.int64,
        pause=poll_pause_cycles,
        blocks=blocks,
    )


# OPT-62. Dedicated communication memory. The original collective ring is never
# used for tagged packets: raw BF16 from another op can forge any 16-bit tag.
@jit
def _sv_pack(src, wire, generation, steps: Constexpr[int]):
    with vf(mode="simd"):
        fm = reg.full_mask(elem_bits=16)
        tag = reg.vdups(generation, dtype=dtypes.uint16)
        for i in range_constexpr(steps):
            a, b = reg.vinterleave(reg.vload(src, 128 * i), tag)
            reg.vstore(wire, 256 * i, a, fm)
            reg.vstore(wire, 256 * i + 128, b, fm)


@jit
def _sv_check(packet, dst, status, generation, steps: Constexpr[int]):
    # Decode and validate the same UB snapshot. No second GM read after polling.
    with vf(mode="simd"):
        fm = reg.full_mask(elem_bits=16)
        tag = reg.vdups(generation, dtype=dtypes.uint16)
        mismatch = reg.vdups(dtypes.uint16(0), dtype=dtypes.uint16)
        for i in range_constexpr(steps):
            x, seen = reg.vdeinterleave(reg.vload(packet, 256 * i), reg.vload(packet, 256 * i + 128))
            mismatch = reg.vbitwise_or(mismatch, reg.vbitwise_xor(seen, tag, mask=fm), mask=fm)
            reg.vstore(dst, 128 * i, x, fm)
        reg.vstore_first(status, 0, reg.vreduce_max(mismatch, mask=fm))


@jit
def _tagged_gather_stripe(
    source: Tensor,
    output: Tensor,
    inbox: Tensor,
    rank_id: dtypes.uint64,
    rows: Constexpr[int],
    cols: Constexpr[int],
    base: Constexpr[int],
    sv: Constexpr[bool],
    block: dtypes.int64,
):
    """Exchange one stripe, shared by standalone AllGather and the fused draft projection."""
    rank = dtypes.int64(rank_id)
    sub = block % 6
    peer = (block // 6 + rank) % WORLD_SIZE
    n = rows * cols // 6
    row = sub * (rows // 6)
    src = from_tensor(source, dtypes.bfloat16, make_layout((n,)), offset=row * cols * 2)
    buf = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((n,)))
    dst = from_tensor(
        output,
        dtypes.bfloat16,
        make_layout((rows // 6, cols), stride=(WORLD_SIZE * cols, 1)),
        offset=(row * WORLD_SIZE + peer) * cols * 2,
    )
    mem_copy(buf, src)
    if peer == rank:
        mem_copy(dst, from_tensor(buf, dtypes.bfloat16, make_layout((rows // 6, cols))))
    else:
        cnt = from_tensor(inbox, dtypes.uint64, make_layout((1,)), offset=base + block * 64).ptr(0)
        seq = scalar.load_bypass(cnt)
        target = scalar.load_bypass(from_tensor(inbox, dtypes.uint64, make_layout((WORLD_SIZE,))).ptr(peer))
        # Private counter per peer and stripe. A faster peer cannot start send k+2
        # until it has consumed k+1, which its partner sends only after reading k.
        bank = base + 4096 + dtypes.int64(seq & dtypes.uint64(1)) * WORLD_SIZE * n * 24
        local = bank + (peer * 6 + sub) * n * 4
        remote = dtypes.int64(target) + bank + (rank * 6 + sub) * n * 4
        recv = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((n,)))
        if sv:
            tx = Buffer(MemLoc.UB, dtypes.uint16, make_layout((2 * n,)))
            rx = Buffer(MemLoc.UB, dtypes.uint16, make_layout((2 * n,)))
            status = Buffer(MemLoc.UB, dtypes.uint16, make_layout((16,)))
            # Each bank starts with tag zero and expects tag 1 on first use.
            # Wrap is safe because each stripe overwrites every word on every visit.
            gen = dtypes.uint16((seq >> 1) + dtypes.uint64(1))
            _sv_pack(from_tensor(buf, dtypes.uint16, make_layout((n,))), tx, gen, n // 128)
            mem_copy(
                _gm_view(remote, n, dtypes.uint32),
                from_tensor(tx, dtypes.uint32, make_layout((n,))),
                options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP),
            )
            pending = dtypes.int32(1)
            while pending != 0:
                mem_copy(
                    from_tensor(rx, dtypes.uint32, make_layout((n,))),
                    from_tensor(inbox, dtypes.uint32, make_layout((n,)), offset=local),
                    options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP),
                )
                _sv_check(rx, from_tensor(recv, dtypes.uint16, make_layout((n,))), status, gen, n // 128)
                vec_sync_notify(PIPE.V, PIPE.S, 3)
                vec_sync_wait(PIPE.V, PIPE.S, 3)
                scalar.data_barrier(scope="ub")
                pending = dtypes.int32(status[0])
        else:
            mem_copy(_gm_view(remote, n, dtypes.bfloat16), buf, options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP))
            vec_sync_pipe(PIPE.MTE3)
            vec_sync_notify(PIPE.MTE3, PIPE.S, 2)
            vec_sync_wait(PIPE.MTE3, PIPE.S, 2)
            token = seq + dtypes.uint64(1)
            scalar.vec_store_bypass(_gm_view(remote + n * 2, 1, dtypes.uint64).ptr(0), token)
            scalar.data_barrier(scope="gm")
            flag = from_tensor(inbox, dtypes.uint64, make_layout((1,)), offset=local + n * 2).ptr(0)
            ready = dtypes.int32(0)
            while ready == 0:
                if scalar.load_bypass(flag) == token:
                    ready = dtypes.int32(1)
            _scalar_to_dma()
            mem_copy(
                recv,
                from_tensor(inbox, dtypes.bfloat16, make_layout((n,)), offset=local),
                options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP),
            )
        mem_copy(dst, from_tensor(recv, dtypes.bfloat16, make_layout((rows // 6, cols))))
        scalar.vec_store_bypass(cnt, seq + dtypes.uint64(1))
        scalar.data_barrier(scope="gm")
    vec_sync_pipe(PIPE.MTE3)


@kernel(schedmode=1)
def _sv_ag_kernel(
    source: Tensor,
    output: Tensor,
    inbox: Tensor,
    rank_id: dtypes.uint64,
    rows: Constexpr[int],
    cols: Constexpr[int],
    base: Constexpr[int],
    sv: Constexpr[bool],
):
    _tagged_gather_stripe(source, output, inbox, rank_id, rows, cols, base, sv, dtypes.int64(get_block_idx()))


@host
def _sv_ag(
    source: Tensor,
    output: Tensor,
    inbox: Tensor,
    rank: dtypes.uint64,
    rows: Constexpr[int],
    cols: Constexpr[int],
    base: Constexpr[int],
    sv: Constexpr[bool],
):
    _sv_ag_kernel[6 * WORLD_SIZE](source, output, inbox, rank, rows, cols, base, sv)


def compile_opt62(rows: int, cols: int, base: int) -> Callable[..., Any]:
    """Compile a private-window gather specialization with disjoint banks."""
    if (rows, cols) not in ((6, 640), (6, 3200), (12, 768), (6, 768)):
        raise ValueError("Unexpected OPT-62 shape")
    from .config import TAGGED_GATHER_BASE

    expected_base = TAGGED_GATHER_BASE
    for r0, c0 in ((6, 640), (6, 3200), (12, 768), (6, 768)):
        if (r0, c0) == (rows, cols):
            if base == expected_base:
                from .._internal import ascendc

                aot = ascendc.program(f"ubmem_opt62_{rows}x{cols}")
                if aot is not None:
                    return aot
            break
        expected_base += 4096 + 2 * WORLD_SIZE * r0 * c0 * 4
    # 38,400 B WKV messages are bandwidth sensitive. Keep the ordered
    # data/flag protocol there and tag each 16-bit payload on shorter paths.
    return dsl.compile(
        _sv_ag,
        dsl.TensorSpec((rows * cols,), dtypes.bfloat16),
        dsl.TensorSpec((WORLD_SIZE * rows * cols,), dtypes.bfloat16),
        dsl.TensorSpec((WINDOW_BYTES,), dtypes.uint8),
        dtypes.uint64,
        rows=rows,
        cols=cols,
        base=base,
        sv=cols != 3200,
    )
