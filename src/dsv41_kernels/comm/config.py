# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TP8 wire layout. Every producer uses the same stride, regardless of enabled kernels."""

from dataclasses import dataclass

from .._internal.core_grid import SUPPORTED_AIC

WORLD_SIZE = 8
TAGGED_GATHER_BASE = 16384
GREEDY_INBOX_OFFSET = 2621440
VERIFY_INBOX_OFFSET = 2752512
RANKS_PER_ISLAND = 4
NUM_SLOTS = 8
MAX_NUMEL = 16 * 5120
BF16_BYTES = 2
DMA_ELEMENTS = 32 // BF16_BYTES
CACHE_LINE_BYTES = 64
FLAG_ROW_BYTES = WORLD_SIZE * CACHE_LINE_BYTES
ENGRAM_AG_MAX_COLS = 3200  # Engram Layer 1 & 14 wkv local shard (6, 3200) BF16
LARGE_AG_AIV_BLOCKS = 64
LARGE_AG_GRIDS = tuple(2 * n for n in SUPPORTED_AIC)
_MIN_WORKERS = min(LARGE_AG_GRIDS) // WORLD_SIZE
LARGE_AG_DMA_ELEMENTS = 32  # 64 B aligned
LARGE_AG_MAX_ROWS = 8
LARGE_AG_MAX_COLS = 16160
LARGE_AG_MAX_LOCAL_NUMEL = LARGE_AG_MAX_ROWS * LARGE_AG_MAX_COLS  # 129,280 BF16 = 258,560 B
LARGE_AG_MAX_COL_CHUNKS = LARGE_AG_MAX_COLS // LARGE_AG_DMA_ELEMENTS
LARGE_AG_MAX_AIV_COL_ELEMS = ((LARGE_AG_MAX_COL_CHUNKS + _MIN_WORKERS - 1) // _MIN_WORKERS) * LARGE_AG_DMA_ELEMENTS
PMSG_LL_CHUNK_PAD_BYTES = 128
PMSG_LL_PER_RANK_BYTES = 32 * 2048  # 65,536 B (fits W4A ZB-LL 32x2048B & W4B P-Msg 4x15488B & W4B ZB-LL 40x1600B)
PMSG_LL_SLOT_BYTES = WORLD_SIZE * PMSG_LL_PER_RANK_BYTES  # 524,288 B (+32 KB/slot)

SLOT_BYTES = max(PMSG_LL_SLOT_BYTES, WORLD_SIZE * 6 * 5120 * BF16_BYTES, LARGE_AG_MAX_LOCAL_NUMEL * BF16_BYTES)
# Keep memory index 1 for the owner window, as in MegaMoE. All offsets below
# are bytes relative to that window, including the table's local entry.
WORKSPACE_ALIGNMENT = 512
RESERVED_BYTES = WORKSPACE_ALIGNMENT
OWNER_MEMORY_INDEX = 1
PEER_TABLE_OFFSET = 0
EPOCH_OFFSET = CACHE_LINE_BYTES
ARRIVE_OFFSET = WORKSPACE_ALIGNMENT
DONE_OFFSET = ARRIVE_OFFSET + NUM_SLOTS * FLAG_ROW_BYTES
DATA_OFFSET = DONE_OFFSET + NUM_SLOTS * FLAG_ROW_BYTES
WINDOW_BYTES = DATA_OFFSET + NUM_SLOTS * SLOT_BYTES

# 40 resident AIVs give each core 128 BF16 elements per 5120-wide row.
AIV_BLOCKS = 40
SLICE_ELEMENTS = MAX_NUMEL // AIV_BLOCKS
GATHER_AIVS_PER_PEER = AIV_BLOCKS // WORLD_SIZE
MAX_GATHER_LOCAL_NUMEL = MAX_NUMEL // WORLD_SIZE
GATHER_SLICE_ELEMENTS = MAX_GATHER_LOCAL_NUMEL // GATHER_AIVS_PER_PEER
MAX_GATHER_LOCAL_BYTES = MAX_GATHER_LOCAL_NUMEL * BF16_BYTES
GATHER_DMA_BYTES = DMA_ELEMENTS * BF16_BYTES


@dataclass(frozen=True, slots=True)
class UbMemConfig:
    """TP8 collective choices fixed before registration and graph capture."""

    world_size: int = WORLD_SIZE
    num_slots: int = NUM_SLOTS
    poll_pause_cycles: int = 8
    enable_large_ag_2d: bool = True
    enable_engram_ag_2d: bool = True
    enable_zb_ag: bool = True

    def __post_init__(self) -> None:
        if type(self.world_size) is not int or self.world_size != WORLD_SIZE:
            raise ValueError("TP8 requires exactly eight ranks")
        if type(self.num_slots) is not int or self.num_slots != NUM_SLOTS:
            raise ValueError("The collective wire format uses eight epoch slots")
        if type(self.poll_pause_cycles) is not int or not 0 <= self.poll_pause_cycles < 2**31:
            raise ValueError("poll_pause_cycles must be a nonnegative int32")
        for switch in (self.enable_large_ag_2d, self.enable_engram_ag_2d, self.enable_zb_ag):
            if type(switch) is not bool:
                raise TypeError("AllGather feature switches must be bool")


def large_ag_blocks(vector_quota: int) -> int:
    """Return a supported number of resident workers or zero when unavailable."""
    return max((n for n in LARGE_AG_GRIDS if n <= vector_quota), default=0)


def slot_index(epoch: int) -> int:
    """Map a device epoch to its circular buffer index."""
    return epoch & (NUM_SLOTS - 1)


def slice_bounds(numel: int, block: int) -> tuple[int, int]:
    """Split whole DMA transfers evenly, including tensors smaller than the grid."""
    chunks = numel // DMA_ELEMENTS
    return block * chunks // AIV_BLOCKS * DMA_ELEMENTS, (block + 1) * chunks // AIV_BLOCKS * DMA_ELEMENTS


def gather_slice_bounds(local_numel: int, sub: int) -> tuple[int, int]:
    """Split one rank's AllGather slice across the 5 AIVs assigned to that peer."""
    chunks = local_numel // DMA_ELEMENTS
    return (
        sub * chunks // GATHER_AIVS_PER_PEER * DMA_ELEMENTS,
        (sub + 1) * chunks // GATHER_AIVS_PER_PEER * DMA_ELEMENTS,
    )
