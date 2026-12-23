"""Cache compiled programs per device without retaining tensors or runner state."""

from collections.abc import Callable
from functools import wraps
from threading import RLock
from typing import ParamSpec, TypeVar

_P = ParamSpec("_P")
_R = TypeVar("_R")


def device_program(factory: Callable[_P, _R]) -> Callable[_P, _R]:
    """Serialize compilation and require eager warmup of each immutable specialization."""
    programs: dict[tuple[object, ...], _R] = {}
    lock = RLock()

    @wraps(factory)
    def get(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        import torch

        key = (torch.npu.current_device(), args, tuple(sorted(kwargs.items())))
        with lock:
            if key not in programs:
                if torch.npu.is_current_stream_capturing():
                    raise RuntimeError(f"Warm up {factory.__name__} before ACLGraph capture")
                programs[key] = factory(*args, **kwargs)
            return programs[key]

    def clear():
        with lock:
            programs.clear()

    setattr(get, "cache_clear", clear)
    return get
