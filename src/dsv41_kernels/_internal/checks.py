"""Metadata-only launch checks shared by tensor entry points."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


def check_device(reference: torch.Tensor, *tensors: torch.Tensor | None) -> None:
    """Require colocated NPU tensors without reading tensor values."""
    if reference.device.type != "npu" or any(x is not None and x.device != reference.device for x in tensors):
        raise ValueError("All operands must be on the same NPU")


def check_tensor(
    tensor: torch.Tensor,
    shape: tuple[int, ...] | None = None,
    dtype: torch.dtype | None = None,
    *,
    contiguous: bool = True,
) -> None:
    """Validate exact layout and storage type before a raw-pointer launch."""
    if shape is not None and tuple(tensor.shape) != shape:
        raise ValueError(f"Expected shape {shape}, got {tuple(tensor.shape)}")
    if dtype is not None and tensor.dtype != dtype:
        raise TypeError(f"Expected {dtype}, got {tensor.dtype}")
    if contiguous and not tensor.is_contiguous():
        raise ValueError("Expected contiguous storage")
