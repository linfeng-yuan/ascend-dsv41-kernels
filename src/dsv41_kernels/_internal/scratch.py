"""Caller-owned workspace cache with distinct eager, stream and graph lifetimes."""

from __future__ import annotations

from collections.abc import Callable, Hashable
from threading import RLock
from typing import TYPE_CHECKING, TypeVar

if TYPE_CHECKING:
    import torch

_T = TypeVar("_T")


class ScratchPool:
    """Own storage for one runner. Retain each capture token until its graph is retired.

    Callers serialize use on a single stream. Separate capture tokens prevent a
    short graph from overwriting a full graph's persistent output addresses.
    """

    def __init__(self) -> None:
        self._lock = RLock()
        self._items: dict[tuple[Hashable, ...], object] = {}

    def get_or_create(
        self,
        key: Hashable,
        factory: Callable[[], _T],
        *,
        device: Hashable,
        stream: Hashable,
        capture: Hashable | None = None,
    ) -> _T:
        """Cache an allocation per concrete device, stream, graph and shape signature."""
        from typing import cast

        slot = (device, stream, capture, key)
        with self._lock:
            if slot not in self._items:
                self._items[slot] = factory()
            return cast(_T, self._items[slot])

    def empty(
        self,
        name: str,
        shape: tuple[int, ...],
        *,
        device: torch.device,
        dtype: torch.dtype,
        capture: Hashable | None = None,
    ) -> torch.Tensor:
        """Get contiguous scratch. A unique graph identifier is mandatory during capture."""
        import torch

        device = torch.device(device)
        stream = 0
        if device.type == "npu":
            if device.index is None:
                device = torch.device("npu", torch.npu.current_device())
            if torch.npu.is_current_stream_capturing() and capture is None:
                raise ValueError("Pass a graph-specific capture token")
            stream = torch.npu.current_stream(device).npu_stream
        return self.get_or_create(
            (name, shape, dtype),
            lambda: torch.empty(shape, device=device, dtype=dtype),
            device=device,
            stream=stream,
            capture=capture,
        )

    def release(self, capture: Hashable | None) -> None:
        """Drop only the retired graph's slots. None retires eager storage."""
        with self._lock:
            for key in tuple(self._items):
                if key[2] == capture:
                    del self._items[key]

    def clear(self) -> None:
        """Release all storage after the owner has drained work and retired every graph."""
        with self._lock:
            self._items.clear()
