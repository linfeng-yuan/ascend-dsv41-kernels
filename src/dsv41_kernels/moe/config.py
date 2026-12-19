# SPDX-License-Identifier: Apache-2.0
"""Compile-time options for native TP8 MXFP4 MoE."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class FP4MoEConfig:
    """MXFP4 split, prefetch, and gate options for the 950DT pipeline."""

    slices: int = 4
    pramp_mode: int = 1
    dn_pramp: bool = True
    midu_bal: bool = True
    tsplit: bool = True
    fast_gate: bool = True

    def __post_init__(self) -> None:
        if self.slices not in (2, 3, 4):
            raise ValueError("Unsupported MXFP4 MoE slice count")
        if self.pramp_mode not in (0, 1, 2):
            raise ValueError("P-Ramp mode must be 0, 1, or 2")
