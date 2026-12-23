"""DeepSeek-V4.1 kernels. Importing this package does not initialize an NPU."""

from importlib import import_module
from types import ModuleType

from ._internal.core_grid import CoreGrid
from .abi import ABI_VERSION, CapabilityReport, check_compatibility
from .version import CHAMPION_BASELINE, __version__

_SUBPACKAGES = ("attention", "comm", "engram", "fused_layer", "moe", "spec_decode")
__all__ = [
    "ABI_VERSION",
    "CHAMPION_BASELINE",
    "CapabilityReport",
    "CoreGrid",
    "__version__",
    "check_compatibility",
    *_SUBPACKAGES,
]


def __getattr__(name: str) -> ModuleType:
    if name not in _SUBPACKAGES:
        raise AttributeError(name)
    return import_module(f".{name}", __name__)
