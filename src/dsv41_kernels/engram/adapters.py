# SPDX-License-Identifier: Apache-2.0
"""Pure-tensor layout validators for DeepSeek-V4.1 TP8 Engram kernels."""

from __future__ import annotations

import torch


def validate_engram_pair_storage(
    pairs: tuple[tuple[torch.Tensor, torch.Tensor | None, int], ...], device: torch.device
) -> list[torch.Tensor] | None:
    """Validate two local Engram embedding tables and flatten their (weight, scale) operands."""
    operands: list[torch.Tensor] = []
    first_dtype = pairs[0][0].dtype
    for w, scale, size in pairs:
        if (
            size <= 0
            or scale is None
            or w.dtype != first_dtype
            or (w.dtype, scale.dtype) not in ((torch.float8_e4m3fn, torch.uint8), (torch.int8, torch.float32))
            or w.shape != (size, 256)
            or scale.shape != (size, 8)
            or w.device != device
            or scale.device != device
            or not w.is_contiguous()
            or not scale.is_contiguous()
        ):
            return None
        operands.extend((w, scale))
    return operands


def validate_six_token_hash_tensors(
    ids: torch.Tensor,
    positions: torch.Tensor,
    query: torch.Tensor,
    history: torch.Tensor,
    valid: torch.Tensor | None,
    active: torch.Tensor | None,
    token_map: torch.Tensor,
    multipliers: torch.Tensor,
    primes: torch.Tensor,
    offsets: torch.Tensor,
) -> bool:
    """Validate the slotless 6-token two-layer Engram hash ABI tensors."""
    return (
        multipliers.shape == (2, 4)
        and primes.shape[-1] == 8
        and primes.numel() == offsets.numel() == 48
        and valid is not None
        and active is not None
        and ids.device.type == "npu"
        and ids.shape == positions.shape == active.shape == (6,)
        and query.ndim == 1
        and 2 <= query.numel() <= 17
        and history.shape == (query.numel() - 1, 3)
        and valid.numel() == 1
        and active.dtype == torch.bool
        and ids.dtype == history.dtype == query.dtype == valid.dtype == torch.int32
        and positions.dtype == torch.int64
        and all(
            t.device == ids.device and t.is_contiguous()
            for t in (ids, positions, query, history, valid, active, token_map, multipliers, primes, offsets)
        )
    )


def validate_engram_wkv_weights(
    rows: torch.Tensor, weight: torch.Tensor, scales: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Validate [6, 6144] BF16 Engram rows and MXFP8 WKV shard weights."""
    if (
        rows.shape != (6, 6144)
        or rows.dtype != torch.bfloat16
        or not rows.is_contiguous()
        or rows.device.type != "npu"
        or weight.device != rows.device
        or scales.device != rows.device
        or weight.shape != (6144, 3200)
        or scales.shape != (96, 3200, 2)
        or weight.dtype != torch.float8_e4m3fn
        or scales.dtype != torch.uint8
        or not weight.T.is_contiguous()
        or not scales.transpose(0, 1).is_contiguous()
    ):
        return None
    return weight.T, scales.transpose(0, 1).view(3200, 192)
