# SPDX-License-Identifier: Apache-2.0
"""Compile-time options for native DeepSeek-V4.1 attention."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class AttentionKernelConfig:
    """Options for the TP8 attention and indexer kernels.

    The score ring is the QSLI consumer's on-chip score ring.
    """

    batch_consistency: bool = False
    score_ring_depth: int = 4
    replicated_qkv_projection: bool = True

    def __post_init__(self) -> None:
        if self.score_ring_depth not in (2, 4):
            raise ValueError("The QSLI score ring depth must be 2 or 4")
