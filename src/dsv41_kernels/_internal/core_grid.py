"""Resident MIX launch geometry. Data layout and logical partitions are separate."""

from dataclasses import dataclass

SUPPORTED_AIC = (28, 32, 36)
# The packed weights and reduction order have 32 logical owners even when
# the stream has a different number of resident Cube/vector pairs.
TRACK_OWNERS = 5120 // 160
PUSH40_LANES = 5120 // 128
VOCAB_TILES = (16160 + 127) // 128


@dataclass(frozen=True, slots=True)
class CoreGrid:
    num_aic: int
    num_aiv: int

    def __post_init__(self) -> None:
        if (
            type(self.num_aic) is not int
            or type(self.num_aiv) is not int
            or self.num_aic not in SUPPORTED_AIC
            or self.num_aiv != 2 * self.num_aic
        ):
            raise ValueError(f"Unsupported MIX grid {self.num_aic}/{self.num_aiv}")

    @property
    def sink_start(self) -> int:
        # Each of the last three odd lanes handles a pair of MHC rows.
        return 2 * (min(TRACK_OWNERS, self.num_aic) - 3) + 1

    @property
    def epoch_owner(self) -> int:
        # Seven odd lanes publish peer releases immediately before the sinks.
        return self.sink_start // 2 - 1

    @property
    def dedup_lane(self) -> int:
        return min(60, self.num_aiv - 1)

    @property
    def down_release_begin(self) -> int:
        # The first 32 down projection jobs write the 2560 columns for Push-40 wave 0.
        return max(0, TRACK_OWNERS - self.num_aic)

    @property
    def w4b_push_lanes(self) -> int:
        return PUSH40_LANES // 2

    @property
    def w4b_epoch_lane(self) -> int:
        return PUSH40_LANES

    @property
    def w4b_sink_start(self) -> int:
        return self.w4b_epoch_lane + 1

    @property
    def w4b_peer_start(self) -> int:
        return self.w4b_sink_start + 3

    @property
    def vocab_waves(self) -> int:
        return (VOCAB_TILES + self.num_aic - 1) // self.num_aic

    @property
    def markov_waves(self) -> int:
        # 32 logical reduction records, including the overlapping end stripe.
        return (32 + self.num_aic - 1) // self.num_aic

    @property
    def context_blocks(self) -> int:
        # 1536 columns, 16-column Cube faces, at least 48 AIVs for TP8 gather.
        return 24 if self.num_aic == 28 else 32

    @property
    def context_columns(self) -> int:
        return 1536 // self.context_blocks

    @property
    def context_l0b_depth(self) -> int:
        # A pair of 64 x 640 FP8 tiles would exceed 64 KiB of L0B.
        return 65536 // (self.context_columns * 640)

    def vector_waves(self, rows: int) -> int:
        return (rows * 10 + self.num_aiv - 1) // self.num_aiv


# Fixed R21, P32 and FP4 packing use these logical owners even on a larger device.
TRACK_F_GRID = CoreGrid(32, 64)
_GRIDS = tuple(CoreGrid(n, n * 2) for n in reversed(SUPPORTED_AIC))


def select_grid(cubes: int, vectors: int, requested: CoreGrid | None = None) -> CoreGrid:
    """Select a supported grid entirely resident on this stream, including idle barrier participants."""
    for grid in _GRIDS if requested is None else (requested,):
        if cubes >= grid.num_aic and vectors >= grid.num_aiv:
            return grid
    raise RuntimeError(f"Insufficient MIX stream quota {cubes}/{vectors} for {requested or '28/56'}")


def stream_grid(stream, requested: CoreGrid | None = None) -> CoreGrid:
    import torch

    quota = torch.npu.get_stream_limit(stream)
    return select_grid(quota["cube_core_num"], quota["vector_core_num"], requested)
