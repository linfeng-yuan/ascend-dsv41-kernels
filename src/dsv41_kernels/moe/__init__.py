# SPDX-License-Identifier: Apache-2.0
"""Public DeepSeek-V4.1 kernel entry points, loaded when selected."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .config import FP4MoEConfig as FP4MoEConfig
    from .mxfp8_linear import run_mxfp8_odd_k_linear as run_mxfp8_odd_k_linear
    from .packing import TP8MoEShard as TP8MoEShard
    from .packing import bind_fp4_moe_weights as bind_fp4_moe_weights
    from .packing import pack_routed_fp4_inplace as pack_routed_fp4_inplace
    from .packing import run_standalone_fp4_moe as run_standalone_fp4_moe
    from .packing import try_mxfp8_odd_k_linear as try_mxfp8_odd_k_linear
    from .tp8_fp4_runner import FP4MoEWeights as FP4MoEWeights
    from .tp8_fp4_runner import TP8FP4MoERunner as TP8FP4MoERunner
    from .tp8_fp4_runner import pack_w2_fp4 as pack_w2_fp4
    from .tp8_fp4_runner import pack_w13_fp4 as pack_w13_fp4

_EXPORTS = {
    "FP4MoEConfig": "config",
    "pack_w13_fp4": "tp8_fp4_runner",
    "pack_w2_fp4": "tp8_fp4_runner",
    "TP8FP4MoERunner": "tp8_fp4_runner",
    "FP4MoEWeights": "tp8_fp4_runner",
    "run_mxfp8_odd_k_linear": "mxfp8_linear",
    "TP8MoEShard": "packing",
    "pack_routed_fp4_inplace": "packing",
    "bind_fp4_moe_weights": "packing",
    "run_standalone_fp4_moe": "packing",
    "try_mxfp8_odd_k_linear": "packing",
}
__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"{__name__} has no attribute {name!r}")
    value = getattr(import_module(f".{module}", __name__), name)
    globals()[name] = value
    return value
