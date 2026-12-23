# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See the upstream CANN software repository for the full text of the License.

"""Native TP8 sparse MLA for the 12.16 A5 mixed-quant ABI.

The same planner runs on AICPU and in CPU tests. Its workspace indices address
physical 16-head slots. Q, O, sinks and optional LSE have eight heads in GM.
The private compiler unit is imported only after argument validation, so fake
execution and offline planning do not require CANNbotDSL.
"""

import math
from functools import cache

import torch

from .._internal.core_grid import SUPPORTED_AIC, TRACK_F_GRID, CoreGrid, select_grid
from .config import AttentionKernelConfig

_DEFAULT_CONFIG = AttentionKernelConfig()

# Public GM tensors always use N1. Only Cube faces and FD scratch use TILE_CUBE_M.
N1 = 8
N2 = 1
D = 512
TILE_N = 128
TILE_CUBE_M = 16
TILE_VEC_M = 8
FP32_LANES = 64
FD_SLOTS_PER_CORE = 2
FD_O_ELEMS = TILE_CUBE_M * D
FD_MS_ELEMS = 2 * TILE_CUBE_M
FD_SLOT_ELEMS = FD_O_ELEMS + FD_MS_ELEMS
FD_BYTES_PER_CORE = FD_SLOTS_PER_CORE * FD_SLOT_ELEMS * 4
WS_BYTES_PER_CORE = FD_BYTES_PER_CORE

# Per-token physical layout: nope[448], rope[64], then inline BF16 scales.
# FP8 E4M3 uses one scale per 32 values: 512 data bytes + 32 scale bytes.
# FP4 E2M1 uses one scale per 16 values: 256 packed bytes + 64 scale bytes.
# The even FP4 value occupies the low nibble; inputs use uint8 byte views.
KV_ROW_BYTES_ORI = 544
KV_ROW_BYTES_CMP = 320
# Rank contracts and hardware limits (not tensor data values).
_TENSOR_RANK_1D = 1
_TENSOR_RANK_2D = 2
_TENSOR_RANK_3D = 3
_TENSOR_RANK_4D = 4
_MAX_PA_BLOCK_SIZE = 1024

AIC_CORE_MAX_NUM = 36
AIV_CORE_MAX_NUM = 72
MQSMLA_METADATA_TOTAL_SIZE = 1024

FA_METADATA_SIZE = 9
FD_METADATA_SIZE = 8
FD_METADATA_BASE = AIC_CORE_MAX_NUM * FA_METADATA_SIZE  # 324
# The first reserved word after FA[36][9] and FD[72][8] stores fdUsedVecNum.
# The consumer uses this uniform count to gate the barrier and FD reduction.
FD_USED_VEC_NUM_WORD = AIC_CORE_MAX_NUM * FA_METADATA_SIZE + AIV_CORE_MAX_NUM * FD_METADATA_SIZE  # 900

FA_CORE_ENABLE_INDEX = 0
FA_BN2_START_INDEX = 1
FA_M_START_INDEX = 2
FA_S2_START_INDEX = 3
FA_BN2_END_INDEX = 4
FA_M_END_INDEX = 5
FA_S2_END_INDEX = 6
FA_FIRST_FD_DATA_WORKSPACE_IDX_INDEX = 7

FD_CORE_ENABLE_INDEX = 0
FD_BN2_IDX_INDEX = 1
FD_M_IDX_INDEX = 2
FD_WORKSPACE_IDX_INDEX = 3
FD_WORKSPACE_NUM_INDEX = 4
FD_M_START_INDEX = 5
FD_M_NUM_INDEX = 6

FA_TOLERANCE_RATIO = 2


# Metadata owns the FD policy. SUPPORT_FD enables the general cost-based planner;
# SELECTIVE_FD_72 independently enables the exact 72-row plan. All other inputs
# use the general planner when SUPPORT_FD is enabled. The attention AICore
# binary supports all three plans.
SUPPORT_FD = True
# Require at least four 128-token tiles of modeled critical-path saving.
# Short-row splits do not amortize partial writes, the barrier and reduction.
FD_MIN_SAVED_TILES = 4
# Target four tiles per FA core: one-tile parts make the serial FD reducer
# more expensive than the work removed from a long, otherwise single-core row.
FD_TARGET_TILES_PER_CORE = 4
# Keep short rows in a single online softmax to avoid independently rounding small groups of valid columns to BF16.
# Long rows can still use FD. This limit does not apply to the fixed five-tile selective plan.
FD_MIN_ROW_TILES = 5
SELECTIVE_FD_72 = True  # Eight groups of nine rows; three split rows per group.


_COST_FULL_TILE = 26
_COST_M_PART = 6


def _get_cube_core_num(device=None):
    """Bound the shared metadata and consumer grid by the current stream."""
    stream = torch.npu.current_stream(device)
    limits = torch.npu.get_stream_limit(stream)
    available = min(limits["cube_core_num"], limits["vector_core_num"] // 2)
    # Both the plan builder and its consumer have to agree on the resident
    # grid even for an intermediate quota, e.g. 30/60 selects the 28/56 plan.
    if available < min(SUPPORTED_AIC):
        return available
    return select_grid(limits["cube_core_num"], limits["vector_core_num"]).num_aic


# AICPU planner: preserve the fixed 1024 batch-relative FA/FD metadata contract.
# SUPPORT_FD is passed at launch; no input values are copied to the host.
# Whole-row mode uses uniform partition. FD mode uses the
# AscendC cost-greedy row/tile scheme and serializes cross-core reduction tasks.


def _md_uniform(a):
    # Initialize every metadata field consumed by attention, including unused FA/FD entries.
    for i in range(0, MQSMLA_METADATA_TOTAL_SIZE):
        a.metadata[i] = 0
    rows_per_core = a.rows // a.blocks
    extra = a.rows % a.blocks
    start = 0
    batch1 = a.batch + 1
    for core in range(0, a.blocks):
        count = rows_per_core
        if core < extra:
            count += 1
        end = start + count
        if count > 0:
            bn2_s = 0
            for b in range(0, batch1):
                if a.cu_q[b] <= start:
                    bn2_s = b
            m_s = start - a.cu_q[bn2_s]
            bn2_e = 0
            for b in range(0, batch1):
                if a.cu_q[b] <= end:
                    bn2_e = b
            m_e = end - a.cu_q[bn2_e]
            fa = FA_METADATA_SIZE * core
            a.metadata[fa + FA_CORE_ENABLE_INDEX] = 1
            a.metadata[fa + FA_BN2_START_INDEX] = bn2_s
            a.metadata[fa + FA_M_START_INDEX] = m_s
            a.metadata[fa + FA_BN2_END_INDEX] = bn2_e
            a.metadata[fa + FA_M_END_INDEX] = m_e
        start = end
    return 0


# AICPU planner adapted from AscendC rsi_qsmla_n8_metadata.
# Work coordinates are (global query row, row-local S2 tile).
# Tile cost = 6*ceil(M/16) + 10*ceil(S2/64), with M=16.
# Greedily assign rows with a half-tail-tile tolerance, then individual tiles
# when FD is allowed; force one tile if needed to guarantee progress.
# A core ending inside a row creates a deferred FD task.
# N2=1 and TND remove the BN2 loop; two AIVs split each physical FD slot.


def _md_row_tiles(w, wc):
    n = 0
    if w > 0:
        n = (w + 127) // 128
    if wc > 0:
        n = n + (wc + 127) // 128
    return n


def _md_row_cost(w, wc):
    cost = 0
    if w > 0:
        cost = _COST_FULL_TILE * (w // 128)
        t = w % 128
        if t != 0:
            cost = cost + _COST_M_PART + 10 * ((t + 63) // 64)
    if wc > 0:
        costc = _COST_FULL_TILE * (wc // 128)
        tc = wc % 128
        if tc != 0:
            costc = costc + _COST_M_PART + 10 * ((tc + 63) // 64)
        cost = cost + costc
    return cost


def _md_row_last(w, wc):
    # Cost of the final tile; CMP follows ORI when present.
    if wc > 0:
        t = wc % 128
        if t == 0:
            return _COST_FULL_TILE
        return _COST_M_PART + 10 * ((t + 63) // 64)
    if w > 0:
        t = w % 128
        if t == 0:
            return _COST_FULL_TILE
        return _COST_M_PART + 10 * ((t + 63) // 64)
    return 0


def _md_tile_cost(w, wc, t):
    # Cost of row-local tile t. Empty rows can follow a completed split row;
    # return zero so the tile loop can advance across them.
    tw = 0
    if w > 0:
        tw = (w + 127) // 128
    if t < tw:
        wt = w % 128
        if wt != 0 and t == tw - 1:
            return _COST_M_PART + 10 * ((wt + 63) // 64)
        return _COST_FULL_TILE
    tc = 0
    if wc > 0:
        tc = (wc + 127) // 128
    if tw + tc == 0:
        return 0
    c = t - tw
    ct = wc % 128
    if ct != 0 and c == tc - 1:
        return _COST_M_PART + 10 * ((ct + 63) // 64)
    return _COST_FULL_TILE


def _md_selective_fd_72(a):
    # Exact 72 x 5-tile contiguous plan: eight 9-row groups on four cores
    # (11/11/11/12 tiles). Three local split rows per group.
    if a.has_cmp != 1:
        return _md_uniform(a)
    for row in range(0, 72):
        if a.win_len[row] != 128 or a.cmp_len[row] != 512:
            return _md_uniform(a)
    for i in range(0, MQSMLA_METADATA_TOTAL_SIZE):
        a.metadata[i] = 0
    for core in range(0, 32):
        group = core // 4
        local = core % 4
        base_tile = group * 45
        start_tile = base_tile
        end_tile = base_tile + 11
        first_fd = group * 6
        if local == 1:
            start_tile = base_tile + 11
            end_tile = base_tile + 22
            first_fd = first_fd + 1
        if local == 2:
            start_tile = base_tile + 22
            end_tile = base_tile + 33
            first_fd = first_fd + 3
        if local == 3:
            start_tile = base_tile + 33
            end_tile = base_tile + 45
            first_fd = first_fd + 5
        start = start_tile // 5
        end = end_tile // 5
        bs = 0
        be = 0
        for bi in range(0, a.batch + 1):
            if a.cu_q[bi] <= start:
                bs = bi
            if a.cu_q[bi] <= end:
                be = bi
        base = core * FA_METADATA_SIZE
        a.metadata[base + FA_CORE_ENABLE_INDEX] = 1
        a.metadata[base + FA_BN2_START_INDEX] = bs
        a.metadata[base + FA_M_START_INDEX] = start - a.cu_q[bs]
        a.metadata[base + FA_S2_START_INDEX] = start_tile % 5
        a.metadata[base + FA_BN2_END_INDEX] = be
        a.metadata[base + FA_M_END_INDEX] = end - a.cu_q[be]
        a.metadata[base + FA_S2_END_INDEX] = end_tile % 5
        a.metadata[base + FA_FIRST_FD_DATA_WORKSPACE_IDX_INDEX] = first_fd
    for task in range(0, 24):
        group = task // 3
        which = task % 3
        row = group * 9 + 2 + 2 * which
        reducer_core = group * 4 + which
        batch = 0
        for bi in range(0, a.batch + 1):
            if a.cu_q[bi] <= row:
                batch = bi
        for half in range(0, 2):
            base = FD_METADATA_BASE + (2 * reducer_core + half) * FD_METADATA_SIZE
            a.metadata[base + FD_CORE_ENABLE_INDEX] = 1
            a.metadata[base + FD_BN2_IDX_INDEX] = batch
            a.metadata[base + FD_M_IDX_INDEX] = row - a.cu_q[batch]
            a.metadata[base + FD_WORKSPACE_IDX_INDEX] = 2 * task
            a.metadata[base + FD_WORKSPACE_NUM_INDEX] = 2
            a.metadata[base + FD_M_START_INDEX] = TILE_VEC_M * half
            a.metadata[base + FD_M_NUM_INDEX] = TILE_VEC_M
    a.metadata[FD_USED_VEC_NUM_WORD] = 48
    a.metadata[FD_USED_VEC_NUM_WORD + 50] = 1
    return 0


def _md_plan(a, fa_m_start, fa_s2_start, fa_m_end, fa_s2_end, fa_first_fd, fd_row, fd_ws, fd_num):
    # The eight per-core scratch arrays are supplied by the AICPU entry.
    if a.rows <= 0 or a.blocks <= 0 or a.blocks > AIC_CORE_MAX_NUM:
        return 1
    if a.support_fd == 2 or a.support_fd == 3:
        selective = 0
        if a.rows == 72 and a.blocks == 32 and a.has_cmp == 1:
            selective = 1
            for row in range(0, 72):
                if a.win_len[row] != 128 or a.cmp_len[row] != 512:
                    selective = 0
        if selective == 1:
            return _md_selective_fd_72(a)
        if a.support_fd == 2:
            return _md_uniform(a)
    if a.support_fd == 0:
        return _md_uniform(a)
    min_row_tiles = FD_MIN_ROW_TILES
    target_tiles_per_core = FD_TARGET_TILES_PER_CORE
    min_saved_tiles = FD_MIN_SAVED_TILES
    if a.support_fd == 4 and a.rows <= 8:
        min_row_tiles = 3
        target_tiles_per_core = 1
        min_saved_tiles = 2
    for i in range(0, MQSMLA_METADATA_TOTAL_SIZE):
        a.metadata[i] = 0

    # Pass 1: total cost, tile count and maximum tiles per row.
    total_cost = 0
    total_tiles = 0
    max_row_tiles = 0
    r = 0
    while r < a.rows:
        w = a.win_len[r]
        wc = 0
        if a.has_cmp == 1:
            wc = a.cmp_len[r]
        rc = _md_row_cost(w, wc)
        rt = _md_row_tiles(w, wc)
        total_cost = total_cost + rc
        total_tiles = total_tiles + rt
        if rt > max_row_tiles:
            max_row_tiles = rt
        r = r + 1

    if max_row_tiles < min_row_tiles:
        return _md_uniform(a)

    # Limit split fanout while retaining at least whole-row parallelism.
    plan_blocks = total_tiles // target_tiles_per_core
    if plan_blocks < a.rows:
        plan_blocks = a.rows
    if plan_blocks > a.blocks:
        plan_blocks = a.blocks
    # Require enough modeled tile savings to amortize staging, synchronization and reduction.
    ceil_rows_blocks = (a.rows + a.blocks - 1) // a.blocks
    fd_floor = (total_tiles + plan_blocks - 1) // plan_blocks
    uniform_crit = ceil_rows_blocks * max_row_tiles
    # Even fewer tiles than cores benefit from splitting a long single row.
    # Gate on saved work, not total occupancy; short balanced rows retain the
    # whole-row path to avoid unnecessary staging and reduction.
    if uniform_crit - fd_floor < min_saved_tiles:
        return _md_uniform(a)

    # Pass 2: greedy core assignment, following CalcSplitPlan/AssignBlocksToCore.
    cur_row = 0
    cur_tile = 0
    finished = 0
    wv = a.win_len[0]
    wcv = 0
    if a.has_cmp == 1:
        wcv = a.cmp_len[0]
    tiles_c = _md_row_tiles(wv, wcv)
    rem_cost = _md_row_cost(wv, wcv)
    last_c = _md_row_last(wv, wcv)
    unassigned = total_cost
    kv_split = 1  # Parts in the currently open split row.
    pre_fd = 0  # Workspace slots occupied by recorded FD tasks.
    num_fd = 0
    used = 0
    core = 0
    while core < plan_blocks:
        if finished == 1:
            break
        # Do not stop when unassigned cost reaches zero: trailing empty rows
        # still need an enabled core to write their outputs.
        fa_first_fd[core] = pre_fd + kv_split - 1
        fa_m_start[core] = cur_row
        fa_s2_start[core] = cur_tile
        limit = unassigned // (plan_blocks - core)
        cost = 0
        blk = 0
        # Assign whole rows, advancing directly past zero-cost empty rows.
        while finished == 0:
            if (
                tiles_c == 0
                or limit + last_c // FA_TOLERANCE_RATIO >= cost + rem_cost
                or (cur_tile == 0 and tiles_c < min_row_tiles and blk == 0)
            ):
                cost = cost + rem_cost
                blk = blk + (tiles_c - cur_tile)
                cur_row = cur_row + 1
                cur_tile = 0
                if cur_row >= a.rows:
                    finished = 1
                else:
                    wv = a.win_len[cur_row]
                    wcv = 0
                    if a.has_cmp == 1:
                        wcv = a.cmp_len[cur_row]
                    tiles_c = _md_row_tiles(wv, wcv)
                    rem_cost = _md_row_cost(wv, wcv)
                    last_c = _md_row_last(wv, wcv)
            else:
                break
        # The FD gate has passed. Half-tile tolerance
        # keeps a split boundary inside the row, matching the AscendC invariant.
        while finished == 0:
            if cur_tile == 0 and tiles_c < min_row_tiles:
                break
            tcost = _md_tile_cost(wv, wcv, cur_tile)
            if limit + tcost // FA_TOLERANCE_RATIO >= cost + tcost:
                cost = cost + tcost
                blk = blk + 1
                rem_cost = rem_cost - tcost
                cur_tile = cur_tile + 1
                if cur_tile >= tiles_c:
                    cur_row = cur_row + 1
                    cur_tile = 0
                    if cur_row >= a.rows:
                        finished = 1
                    else:
                        wv = a.win_len[cur_row]
                        wcv = 0
                        if a.has_cmp == 1:
                            wcv = a.cmp_len[cur_row]
                        tiles_c = _md_row_tiles(wv, wcv)
                        rem_cost = _md_row_cost(wv, wcv)
                        last_c = _md_row_last(wv, wcv)
            else:
                break
        # Force one tile to guarantee forward progress.
        if blk == 0 and finished == 0:
            tcost = _md_tile_cost(wv, wcv, cur_tile)
            cost = cost + tcost
            blk = 1
            rem_cost = rem_cost - tcost
            cur_tile = cur_tile + 1
            if cur_tile >= tiles_c:
                cur_row = cur_row + 1
                cur_tile = 0
                if cur_row >= a.rows:
                    finished = 1
                else:
                    wv = a.win_len[cur_row]
                    wcv = 0
                    if a.has_cmp == 1:
                        wcv = a.cmp_len[cur_row]
                    tiles_c = _md_row_tiles(wv, wcv)
                    rem_cost = _md_row_cost(wv, wcv)
                    last_c = _md_row_last(wv, wcv)
        fa_m_end[core] = cur_row
        fa_s2_end[core] = cur_tile
        unassigned = unassigned - cost
        # Record a deferred FD task when the cursor passes the previous split row.
        if core > 0:
            if kv_split > 1:
                if cur_row != fa_m_end[core - 1]:
                    fd_row[num_fd] = fa_m_end[core - 1]
                    fd_ws[num_fd] = pre_fd
                    fd_num[num_fd] = kv_split
                    num_fd = num_fd + 1
                    pre_fd = pre_fd + kv_split
                    kv_split = 1
        # An unfinished row at this core boundary adds one pending partial.
        if cur_tile > 0:
            kv_split = kv_split + 1
        used = core + 1
        core = core + 1

    # Serialize the plan into the fixed 1024-word metadata layout.
    i = 0
    while i < a.blocks:
        base = i * FA_METADATA_SIZE
        if i < used:
            a.metadata[base + FA_CORE_ENABLE_INDEX] = 1
            batch_start = 0
            batch_end = 0
            for batch_index in range(0, a.batch + 1):
                if a.cu_q[batch_index] <= fa_m_start[i]:
                    batch_start = batch_index
                if a.cu_q[batch_index] <= fa_m_end[i]:
                    batch_end = batch_index
            a.metadata[base + FA_BN2_START_INDEX] = batch_start
            a.metadata[base + FA_BN2_END_INDEX] = batch_end
            a.metadata[base + FA_M_START_INDEX] = fa_m_start[i] - a.cu_q[batch_start]
            a.metadata[base + FA_S2_START_INDEX] = fa_s2_start[i]
            a.metadata[base + FA_M_END_INDEX] = fa_m_end[i] - a.cu_q[batch_end]
            a.metadata[base + FA_S2_END_INDEX] = fa_s2_end[i]
            a.metadata[base + FA_FIRST_FD_DATA_WORKSPACE_IDX_INDEX] = fa_first_fd[i]
        i = i + 1
    # FD task t maps to AIVs 2*t and 2*t+1, each handling eight physical heads.
    # At most used-1 tasks require fewer than 2*blocks AIVs.
    j = 0
    while j < 2 * num_fd:
        base = FD_METADATA_BASE + j * FD_METADATA_SIZE
        t = j // 2
        a.metadata[base + FD_CORE_ENABLE_INDEX] = 1
        fd_batch_index = 0
        for batch_index in range(0, a.batch + 1):
            if a.cu_q[batch_index] <= fd_row[t]:
                fd_batch_index = batch_index
        a.metadata[base + FD_BN2_IDX_INDEX] = fd_batch_index
        a.metadata[base + FD_M_IDX_INDEX] = fd_row[t] - a.cu_q[fd_batch_index]
        a.metadata[base + FD_WORKSPACE_IDX_INDEX] = fd_ws[t]
        a.metadata[base + FD_WORKSPACE_NUM_INDEX] = fd_num[t]
        a.metadata[base + FD_M_START_INDEX] = (j % 2) * TILE_VEC_M
        a.metadata[base + FD_M_NUM_INDEX] = TILE_VEC_M
        j = j + 1
    # Publish the uniform reducer count; zero skips the FD barrier and reduction.
    a.metadata[FD_USED_VEC_NUM_WORD] = 2 * num_fd
    return 0


def build_qsmla_n8_metadata(
    ori_topk_length: torch.Tensor,
    cmp_topk_length: torch.Tensor,
    *,
    cu_seqlens_q: torch.Tensor | None = None,
    seqused_q=None,
    seqused_ori_kv=None,
    seqused_cmp_kv=None,
    batch_size=None,
    max_seqlen_q=None,
    max_seqlen_ori_kv=None,
    max_seqlen_cmp_kv=None,
    num_heads_q: int = 8,
    num_heads_kv: int = 1,
    head_dim: int = 512,
    quant_mode: int = 1,
    layout_q="TND",
    layout_kv="PA_BBND",
    has_ori_kv=True,
    has_cmp_kv=True,
    split_kv: bool = True,
) -> torch.Tensor:
    """Generate batch-relative FA/FD metadata on AICPU.

    SELECTIVE_FD_72 selects the exact 72-row plan when eligible. Otherwise
    SUPPORT_FD enables cost-based splitting, or False selects whole rows.
    Set split_kv=False for a plan shared across layers with different sparse
    lengths. That plan depends only on query spans; length values are not read.
    fd_used_vec_num controls the attention kernel's reduction barrier.
    """
    for name, value in (
        ("ori_topk_length", ori_topk_length),
        ("cmp_topk_length", cmp_topk_length),
    ):
        if (
            not isinstance(value, torch.Tensor)
            or value.dtype != torch.int32
            or value.dim() != 2
            or value.shape[1] != num_heads_kv
            or value.shape[0] <= 0
        ):
            raise ValueError(f"Invalid input: {name} must be an int32 tensor of shape [T1, N2]")
        if not value.is_contiguous():
            raise ValueError(f"Invalid input: {name} must be contiguous (flat AICPU indexing)")
    if ori_topk_length.shape != cmp_topk_length.shape:
        raise ValueError("Invalid input: topk_length tensors must have the same shape")
    if (num_heads_q, num_heads_kv, head_dim, quant_mode) != (N1, N2, D, 1):
        raise ValueError("Invalid input: metadata supports num_heads_q=8, num_heads_kv=1, head_dim=512, quant_mode=1")
    if layout_q != "TND" or layout_kv != "PA_BBND" or not has_ori_kv:
        raise ValueError("Invalid input: metadata supports TND / PA_BBND with has_ori_kv=True")
    device = ori_topk_length.device
    if cmp_topk_length.device != device:
        raise ValueError("Invalid input: topk_length tensors must live on the same device")

    rows = ori_topk_length.shape[0]
    blocks = _get_cube_core_num(device)
    if not 0 < blocks <= AIC_CORE_MAX_NUM or rows > 2147483647:
        raise ValueError("Invalid input: rows and cube core count must fit positive int32 metadata")

    # No input tensor values are read on the host:
    # cu_seqlens_q only needs to be a well-formed [B+1] int32 span on the device.
    if cu_seqlens_q is None:
        cu_q = torch.tensor([0, rows], dtype=torch.int32, device=device)
    else:
        cu_q = cu_seqlens_q
        if cu_q.dtype != torch.int32 or cu_q.dim() != 1 or cu_q.numel() < 2 or cu_q.device != device:
            raise ValueError("Invalid input: cu_seqlens_q must be a 1-D int32 tensor on the same device")
        if not cu_q.is_contiguous():
            raise ValueError("Invalid input: cu_seqlens_q must be contiguous")

    batch = cu_q.numel() - 1
    from .qsmla_n8_dsl import _get_compiled_metadata, current_raw_stream

    compiled = _get_compiled_metadata()
    with torch.npu.device(device):
        metadata = torch.empty(MQSMLA_METADATA_TOTAL_SIZE, dtype=torch.int32, device=device)
        compiled.launch(
            current_raw_stream(device.index),
            metadata=metadata.data_ptr(),
            cu_q=cu_q.data_ptr(),
            rows=rows,
            blocks=blocks,
            batch=batch,
            win_len=ori_topk_length.data_ptr(),
            cmp_len=cmp_topk_length.data_ptr(),
            has_cmp=int(has_cmp_kv),
            support_fd=(
                0
                if not split_kv
                else 2 + int(SUPPORT_FD)
                if SELECTIVE_FD_72 and rows == 72 and blocks == 32 and has_cmp_kv
                else 4
                if SUPPORT_FD and rows <= 8
                else int(SUPPORT_FD)
            ),
        )
    return metadata


def _validate_inputs(
    q,
    *,
    ori_kv=None,
    cmp_kv=None,
    ori_sparse_indices=None,
    cmp_sparse_indices=None,
    ori_block_table=None,
    cmp_block_table=None,
    cu_seqlens_q=None,
    seqused_q=None,
    seqused_ori_kv=None,
    seqused_cmp_kv=None,
    ori_topk_length=None,
    cmp_topk_length=None,
    sinks=None,
    metadata=None,
    quant_mode,
    layout_q="TND",
    layout_kv="PA_BBND",
):
    """Validate tensor metadata only; never read tensor values on the host.

    Callers supply valid prefix sums, sequence lengths and active indices.
    seqused_q, when supplied, must equal the cu_seqlens_q spans (no padding).
    """
    if ori_kv is None:
        raise ValueError("Invalid input: ori_kv is required")
    if str(layout_q).upper() != "TND" or str(layout_kv).upper() != "PA_BBND":
        raise ValueError("Invalid input: rsi_qsmla_n8 supports only layout_q='TND' and layout_kv='PA_BBND'")
    if int(quant_mode) != 1:
        raise ValueError("Invalid input: rsi_qsmla_n8 supports only quant_mode=1")

    if not isinstance(q, torch.Tensor):
        raise TypeError("Invalid input: q must be a torch.Tensor")
    if q.dtype != torch.bfloat16 or q.dim() != _TENSOR_RANK_3D or int(q.shape[-1]) != D:
        raise ValueError("Invalid input: q must be a BF16 TND tensor with shape [T1, N1, 512]")
    rows, n1 = int(q.shape[0]), int(q.shape[1])
    if n1 != N1:
        raise ValueError(f"N1 must be {N1} (the only supported query-head count), got {n1}")
    if rows <= 0:
        raise ValueError("Invalid input: q must contain at least one token")

    if cu_seqlens_q is None:
        raise ValueError(
            "Invalid input: cu_seqlens_q is required for TND varlen and is never synthesized: "
            "pass an int32 [B+1] prefix-sum tensor ending at q.shape[0]"
        )
    if (
        not isinstance(cu_seqlens_q, torch.Tensor)
        or cu_seqlens_q.dtype != torch.int32
        or cu_seqlens_q.dim() != _TENSOR_RANK_1D
    ):
        raise ValueError("Invalid input: cu_seqlens_q must be an int32 tensor of shape (B+1,)")
    if cu_seqlens_q.numel() < 2:
        raise ValueError("Invalid input: cu_seqlens_q must describe at least one batch")
    b = cu_seqlens_q.numel() - 1

    if seqused_q is not None:
        if not isinstance(seqused_q, torch.Tensor):
            raise TypeError("Invalid input: seqused_q must be a torch.Tensor when provided")
        if seqused_q.dtype != torch.int32 or seqused_q.dim() != _TENSOR_RANK_1D:
            raise ValueError("Invalid input: seqused_q must be a 1-D int32 tensor of shape (B,)")
        if seqused_q.numel() != b:
            raise ValueError("Invalid input: seqused_q must have one length per cu_seqlens_q batch")

    for name, seqused in (
        ("seqused_ori_kv", seqused_ori_kv),
        ("seqused_cmp_kv", seqused_cmp_kv),
    ):
        if seqused is None:
            continue
        if not isinstance(seqused, torch.Tensor):
            raise TypeError(f"Invalid input: {name} must be a torch.Tensor when provided")
        if seqused.dtype != torch.int32 or seqused.dim() != _TENSOR_RANK_1D:
            raise ValueError(f"Invalid input: {name} must be a 1-D int32 tensor of shape (B,)")
        if int(seqused.numel()) != b:
            raise ValueError(f"Invalid input: {name} must have one entry per batch element (B={b})")

    has_cmp = cmp_kv is not None or cmp_sparse_indices is not None or cmp_block_table is not None
    if has_cmp:
        if cmp_kv is None or cmp_sparse_indices is None or cmp_block_table is None:
            raise ValueError("ORI_CMP_SPARSE requires cmp_kv, cmp_sparse_indices, cmp_block_table together")
    elif cmp_topk_length is not None:
        raise ValueError("Invalid input: cmp inputs are not valid for ORI_SPARSE")

    _validate_pa_side(ori_kv, ori_block_table, name="ori_kv", row_bytes=KV_ROW_BYTES_ORI)
    _validate_indices(ori_sparse_indices, name="ori_sparse_indices", rows=rows)
    _validate_lengths(ori_topk_length, name="ori_topk_length", rows=rows)

    if has_cmp:
        _validate_pa_side(cmp_kv, cmp_block_table, name="cmp_kv", row_bytes=KV_ROW_BYTES_CMP)
        _validate_indices(cmp_sparse_indices, name="cmp_sparse_indices", rows=rows)
        _validate_lengths(cmp_topk_length, name="cmp_topk_length", rows=rows)

    if sinks is None:
        raise ValueError("Invalid input: sinks is required: pass an FP32 [N1] tensor shared by all batches")
    if not isinstance(sinks, torch.Tensor) or sinks.dtype != torch.float32 or tuple(sinks.shape) != (n1,):
        raise ValueError("Invalid input: sinks must be an FP32 tensor with shape [N1], shared by all batches")

    if metadata is None:
        raise ValueError(
            "Invalid input: metadata is required and is never synthesized: generate it with "
            "rsi_qsmla_n8_metadata(ori_topk_length, cmp_topk_length, "
            "num_heads_q=8, num_heads_kv=1, head_dim=512, quant_mode=1, has_cmp_kv=...) and pass "
            "the result in (two-stage call)"
        )
    if not isinstance(metadata, torch.Tensor):
        raise TypeError("Invalid input: metadata must be a torch.Tensor")
    if (
        metadata.dtype != torch.int32
        or metadata.dim() != _TENSOR_RANK_1D
        or metadata.numel() != MQSMLA_METADATA_TOTAL_SIZE
    ):
        raise ValueError(
            "Invalid input: metadata must be a 1-D int32 tensor with exactly "
            f"{MQSMLA_METADATA_TOTAL_SIZE} elements (fixed shape)"
        )


def _validate_pa_side(kv, block_table, *, name, row_bytes):
    if not isinstance(kv, torch.Tensor) or not isinstance(block_table, torch.Tensor):
        raise TypeError(f"Invalid input: {name} and {name}_block_table must be torch.Tensor")
    if (
        kv.dtype != torch.uint8
        or kv.dim() != _TENSOR_RANK_4D
        or int(kv.shape[2]) != N2
        or int(kv.shape[-1]) != row_bytes
    ):
        side = "FP8 (ori)" if name != "cmp_kv" else "FP4 (cmp)"
        raise ValueError(
            f"Invalid input: {name} must be a uint8 [blocknum, blocksize, 1, {row_bytes}] "
            f"tensor ({side} byte view); got shape {tuple(kv.shape)}, "
            f"dtype {kv.dtype}"
        )
    if int(kv.shape[0]) <= 0 or int(kv.shape[1]) <= 0:
        raise ValueError(f"Invalid input: {name} must be non-empty")
    if (
        block_table.dtype != torch.int32
        or block_table.dim() != _TENSOR_RANK_2D
        or int(block_table.shape[0]) <= 0
        or int(block_table.shape[1]) <= 0
    ):
        raise ValueError(f"Invalid input: {name}_block_table must be a non-empty int32 [batch, num_blocks] tensor")
    bs = int(kv.shape[1])
    strides = tuple(kv.stride())
    page_stride = int(kv.stride(0))  # The uint8 page stride is measured in bytes, independently of page length.
    if strides[1:] != (N2 * row_bytes, row_bytes, 1):
        raise ValueError(
            f"Invalid input: {name} only supports axis-0 non-contiguity; "
            f"page dimensions must be contiguous, got strides {strides}"
        )
    if page_stride < bs * N2 * row_bytes:
        raise ValueError(
            f"Invalid input: {name} page stride must be at least {bs * N2 * row_bytes} "
            "bytes (positive, non-overlapping pages)"
        )
    if bs > _MAX_PA_BLOCK_SIZE:
        raise ValueError("PA block size must be in 1..1024")


def _validate_indices(idx, *, name, rows):
    if not isinstance(idx, torch.Tensor) or idx.dtype != torch.int32:
        raise ValueError(f"Invalid input: {name} must be an int32 torch.Tensor")
    if idx.dim() != _TENSOR_RANK_3D or int(idx.shape[0]) != rows or int(idx.shape[1]) != N2:
        raise ValueError(
            f"Invalid input: {name} must be int32 with shape [T1, 1, K] (one row per query token, {rows} rows)"
        )
    k = int(idx.shape[2])
    if k <= 0:
        raise ValueError(f"Invalid input: {name} must have at least one index column")


def _validate_lengths(x, *, name, rows):
    if x is None:
        return
    if not isinstance(x, torch.Tensor) or x.dtype != torch.int32:
        raise ValueError(f"Invalid input: {name} must be an int32 torch.Tensor")
    if x.dim() != _TENSOR_RANK_2D or int(x.shape[0]) != rows or int(x.shape[1]) != N2:
        raise ValueError(f"Invalid input: {name} must be int32 with shape [T1, 1]")


def _addr_tab_w(k: int) -> int:
    """Pad logical sparse columns to a full 128-token tile in either UB mode."""
    return ((k + TILE_N - 1) // TILE_N) * TILE_N


def _allocate_mla_workspace(
    metadata: torch.Tensor, blocks: int, addr_bytes: int
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if not 0 < blocks <= AIC_CORE_MAX_NUM:
        raise ValueError(f"Invalid input: core count must be in 1..{AIC_CORE_MAX_NUM}, got {blocks}")
    ws_bytes = blocks * WS_BYTES_PER_CORE
    # Allocation only: avoid a zeros device op during ACLGraph capture.
    # Each producer writes the live half of its FD slot before publication.
    # Append the prepass row-index table to the same device allocation.
    # The kernel writes and reads the table without host staging or H2D copies.
    storage = torch.empty(ws_bytes + addr_bytes, dtype=torch.uint8, device=metadata.device)
    if addr_bytes:
        return storage[:ws_bytes], storage[ws_bytes:]
    return storage, None


def fused_mla_workspace_bytes(num_tokens: int, swa_only: bool, grid: CoreGrid = TRACK_F_GRID) -> tuple[int, int]:
    """Return both byte counts for the R21/WO_A and Track F launch layout."""
    if num_tokens not in (5, 6) or (num_tokens == 5 and not swa_only):
        raise ValueError("Fused MLA requires five SWA-only rows or six rows")
    blocks = grid.num_aic
    columns = _addr_tab_w(256 if num_tokens == 5 else 128)
    if not swa_only:
        columns += _addr_tab_w(512)
    return blocks * WS_BYTES_PER_CORE, (num_tokens + blocks) * columns * 4


def allocate_fused_mla_workspace(
    metadata: torch.Tensor, *, num_tokens: int, swa_only: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Allocate the workspace and address views for one resident fused MLA launch.

    Pass the launch's MLA metadata and the same `num_tokens` and `swa_only`
    values used by the fused layer. Supports five-row draft SWA and six-row
    SWA or compressed MLA. The caller owns and may reuse both uint8 views for
    ordered launches or graph replay.
    """
    blocks = _get_cube_core_num(metadata.device)
    grid = CoreGrid(blocks, 2 * blocks)
    _, address_bytes = fused_mla_workspace_bytes(num_tokens, swa_only, grid)
    workspace, addresses = _allocate_mla_workspace(metadata, grid.num_aic, address_bytes)
    assert addresses is not None
    return workspace, addresses


def run_qsmla_n8(
    q: torch.Tensor,
    ori_kv: torch.Tensor,
    ori_sparse_indices: torch.Tensor,
    ori_block_table: torch.Tensor,
    ori_topk_length: torch.Tensor,
    out: torch.Tensor,
    sinks: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    metadata: torch.Tensor,
    scale: float,
    *,
    cmp_kv: torch.Tensor | None = None,
    cmp_sparse_indices: torch.Tensor | None = None,
    cmp_block_table: torch.Tensor | None = None,
    cmp_topk_length: torch.Tensor | None = None,
    config: AttentionKernelConfig = _DEFAULT_CONFIG,
    lse: torch.Tensor | None = None,
) -> None:
    """Write BF16 [T,8,512] output and optional FP32 [1,T,8] LSE using the paired plan."""
    _validate_inputs(
        q,
        ori_kv=ori_kv,
        cmp_kv=cmp_kv,
        ori_sparse_indices=ori_sparse_indices,
        cmp_sparse_indices=cmp_sparse_indices,
        ori_block_table=ori_block_table,
        cmp_block_table=cmp_block_table,
        cu_seqlens_q=cu_seqlens_q,
        ori_topk_length=ori_topk_length,
        cmp_topk_length=cmp_topk_length,
        sinks=sinks,
        metadata=metadata,
        quant_mode=1,
        layout_q="TND",
        layout_kv="PA_BBND",
    )
    return_softmax_lse = lse is not None
    for name, tensor, shape, dtype in (
        ("out", out, tuple(q.shape), torch.bfloat16),
        ("lse", lse, (N2, q.shape[0], q.shape[1]), torch.float32),
    ):
        if name == "lse" and not return_softmax_lse:
            continue
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(f"Invalid input: {name} must be a caller-allocated tensor")
        if tuple(tensor.shape) != shape or tensor.dtype != dtype or not tensor.is_contiguous():
            raise ValueError(f"Invalid input: {name} must be contiguous {dtype} {shape}")
    for name, tensor in (
        ("q", q),
        ("sinks", sinks),
        ("metadata", metadata),
        ("cu_seqlens_q", cu_seqlens_q),
        ("ori_sparse_indices", ori_sparse_indices),
        ("ori_block_table", ori_block_table),
        ("ori_topk_length", ori_topk_length),
        ("cmp_sparse_indices", cmp_sparse_indices),
        ("cmp_block_table", cmp_block_table),
        ("cmp_topk_length", cmp_topk_length),
        ("out", out),
        ("lse", lse),
    ):
        if tensor is not None and (tensor.device != q.device or not tensor.is_contiguous()):
            raise ValueError(f"{name} must be contiguous on the query device")
    if ori_kv.device != q.device or (cmp_kv is not None and cmp_kv.device != q.device):
        raise ValueError("KV pages must be on the query device")

    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("softmax_scale must be finite and positive")

    from .qsmla_n8_dsl import _get_compiled_variant, _select_addr_mode

    # An absent length tensor activates all sparse-index columns; the kernel
    # reads K from the index shape without allocating a replacement tensor.
    addr_bytes = 0
    blocks = _get_cube_core_num(metadata.device)
    addr_mode = _select_addr_mode(
        ori_kv,
        ori_block_table,
        ori_sparse_indices,
        cmp_kv,
        cmp_block_table,
        cmp_sparse_indices,
    )
    if (
        addr_mode in ("local", "local32")
        and (q.shape[0] == 6 or (q.shape[0] == 7 and addr_mode == "local32" and blocks == 32))
        and not return_softmax_lse
        and cmp_kv is not None
        and cu_seqlens_q.numel() == 2
        and ori_sparse_indices.shape[2] == 128
        and cmp_sparse_indices is not None
        and cmp_sparse_indices.shape[2] == 512
        and ori_topk_length is not None
        and cmp_topk_length is not None
        and blocks >= 28
    ):
        addr_mode = "compact32" if addr_mode == "local32" else "decode"
    elif (
        addr_mode == "local32"
        and cmp_kv is None
        and q.shape[0] in (5, 6)
        and cu_seqlens_q.numel() == 2
        and ori_sparse_indices.shape[2] == (256 if q.shape[0] == 5 else 128)
        and ori_topk_length is not None
        and not return_softmax_lse
    ):
        addr_mode = "swa32"
    if addr_mode != "off":
        columns = _addr_tab_w(ori_sparse_indices.shape[2])
        if cmp_sparse_indices is not None:
            columns += _addr_tab_w(cmp_sparse_indices.shape[2])
        addr_bytes = q.shape[0] * columns * 4
        if addr_mode in ("local", "local32", "decode", "decode32", "compact32", "swa32"):
            # The table base identifies the core-local copy. Each AIV writes disjoint columns of the full logical row.
            addr_bytes = (q.shape[0] + blocks) * columns * 4
    # Allocate FD staging and the address table together.
    workspace, addr_ws = _allocate_mla_workspace(metadata, blocks, addr_bytes)
    tensors = (
        q,
        ori_kv,
        ori_sparse_indices,
        ori_block_table,
        ori_topk_length,
        out,
        sinks,
        cu_seqlens_q,
        metadata,
        workspace,
        cmp_kv,
        cmp_sparse_indices,
        cmp_block_table,
        cmp_topk_length,
        lse if return_softmax_lse else None,
    )
    compiled = _get_compiled_variant(
        cmp_kv is not None,
        ori_topk_length is not None,
        cmp_topk_length is not None,
        return_softmax_lse,
        addr_mode,
    )
    # AOT fixes absent Tensor parameters at compile time and removes them from
    # the runtime signature. Remaining Tensor arguments keep their order.
    batch_consistency = int(config.batch_consistency)
    compiled(
        *(tensor for tensor in tensors if tensor is not None),
        scale,
        batch_consistency,
        *([addr_ws] if addr_ws is not None else []),
    )


@cache
def _compile_draft_mx():
    import cannbotdsl as d
    from cannbotdsl import PIPE, Buffer, MemLoc, Tensor, get_block_idx, get_ctrl, host, kernel, mem_copy, set_ctrl
    from cannbotdsl import dtypes as dt
    from cannbotdsl.lang import vf
    from cannbotdsl.ops import reg
    from cannbotdsl.ops.sync import vec_pipe_barrier
    from cannbotdsl.tensor import from_tensor, make_layout

    @kernel(schedmode=1)
    def _draft_mx(x: Tensor, q: Tensor, scales: Tensor):
        core = dt.int64(get_block_idx())
        col = core * 128
        saved = get_ctrl()
        set_ctrl(saved & ~((1 << 60) | (1 << 48)))
        src = Buffer(MemLoc.UB, dt.bfloat16, make_layout((5, 128)))
        out = Buffer(MemLoc.UB, dt.float8_e4m3fn, make_layout((5, 128)))
        sf = Buffer(MemLoc.UB, dt.uint8, make_layout((32,)))
        mem_copy(src, x[0:5, col : col + 128])
        vec_pipe_barrier(PIPE.ALL)
        inp = src.reshape(640)
        dest = out.reshape(640)
        with vf(mode="simd"):
            fm = reg.full_mask()
            half, _ = reg.update_mask(32, elem_bits=32)
            lane = reg.varange(dt.uint32(0), dt.uint32)
            hi = reg.vadds(
                reg.vbitwise_and(lane, reg.vdups(dt.uint32(31), dtype=dt.uint32), mask=fm), dt.uint32(32), mask=fm
            )
            z = reg.vdups(dt.uint32(0), dtype=dt.uint32)
            e8 = reg.vdups(dt.uint32(8), dtype=dt.uint32)
            e254 = reg.vdups(dt.uint32(254), dtype=dt.uint32)
            e255 = reg.vdups(dt.uint32(255), dtype=dt.uint32)
            for j in d.range(10, unroll=2):
                val = reg.vcast(
                    reg.vload_unpack(inp, j * 64, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=fm
                )
                exp = reg.vbitwise_and(reg.vshr(reg.vreinterpret(val, dt.uint32), 23, mask=fm), e255, mask=fm)
                lo_max = reg.vdup(reg.vreduce_max(exp, mask=half), mask=fm)
                hi_max = reg.vdup(reg.vreduce_max(reg.vgather_reg(exp, hi), mask=half), mask=fm)
                peak = reg.vselect(lo_max, hi_max, cond_mask=half)
                code = reg.vsub(reg.vmax(peak, e8, mask=fm), e8, mask=fm)
                special = reg.veqs(peak, dt.uint32(255), mask=fm)
                code = reg.vselect(e255, code, cond_mask=special)
                rev = reg.vsub(e254, code, mask=fm)
                inv = reg.vshl(reg.vselect(z, rev, cond_mask=reg.veqs(code, dt.uint32(0), mask=fm)), 23, mask=fm)
                scaled = reg.vmul(val, reg.vreinterpret(inv, dt.float32), mask=fm)
                scaled = reg.vselect(reg.vreinterpret(z, dt.float32), scaled, cond_mask=special)
                bits = reg.vcast(scaled, dt.float8_e4m3fn, mask=fm, saturate=True)
                reg.vstore_pack(dest, j * 64, bits, fm, pack_mode=reg.PackMode.B32_TO_B8)
                idx = (j % 2) * 10 + (j // 2) * 2
                reg.vstore_first(sf, idx, reg.vreinterpret_lanes(code, dt.uint8))
                reg.vstore_first(sf, idx + 1, reg.vreinterpret_lanes(reg.vgather_reg(code, hi), dt.uint8))
            reg.vmem_bar(mode="vst_vld")
        vec_pipe_barrier(PIPE.ALL)
        mem_copy(q[0:5, col : col + 128], out)
        mem_copy(from_tensor(scales, dt.uint8, make_layout((20,)), offset=core * 20), sf[:20])
        vec_pipe_barrier(PIPE.MTE3)
        set_ctrl(saved)

    @host
    def invoke(x, q, scales):
        _draft_mx[40](x, q, scales)

    return d.compile(
        invoke,
        d.TensorSpec((5, 5120), dt.bfloat16),
        d.TensorSpec((5, 5120), dt.float8_e4m3fn),
        d.TensorSpec((800,), dt.uint8),
    )


def draft_mx(x):
    q = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    sf = torch.empty(800, dtype=torch.uint8, device=x.device)
    _compile_draft_mx()(x, q, sf)
    return q, sf.view(torch.int16).view(80, 5).T
