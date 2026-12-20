# SPDX-License-Identifier: Apache-2.0
"""Public DeepSeek-V4.1 kernel entry points, loaded when selected."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .compose import compile_fused_decode_layer as compile_fused_decode_layer
    from .compose import fused_decode_layer as fused_decode_layer
    from .hc_pre_norm import run_gate_hc_tail_collapse as run_gate_hc_tail_collapse
    from .hc_pre_norm import run_hc_boot as run_hc_boot
    from .hc_pre_norm import run_initial_hc_pre_norm as run_initial_hc_pre_norm
    from .mhc import run_mhc_into as run_mhc_into
    from .spec import BackEndKind as BackEndKind
    from .spec import ConsumerShortFrontBundle as ConsumerShortFrontBundle
    from .spec import FrontEndKind as FrontEndKind
    from .spec import FusedAttentionBundle as FusedAttentionBundle
    from .spec import FusedLayerResult as FusedLayerResult
    from .spec import FusedLayerSpec as FusedLayerSpec
    from .spec import FusedMHCBundle as FusedMHCBundle
    from .spec import FusedMoEBundle as FusedMoEBundle
    from .spec import MHCInputs as MHCInputs
    from .spec import MHCOutputs as MHCOutputs
    from .spec import MLATensors as MLATensors
    from .spec import MoEBodyTensors as MoEBodyTensors
    from .spec import MoEHeadTensors as MoEHeadTensors
    from .spec import R21FrontBundle as R21FrontBundle
    from .spec import W4AInputs as W4AInputs

_EXPORTS = {
    "FrontEndKind": "spec",
    "BackEndKind": "spec",
    "FusedLayerSpec": "spec",
    "W4AInputs": "spec",
    "MLATensors": "spec",
    "FusedAttentionBundle": "spec",
    "MHCInputs": "spec",
    "MHCOutputs": "spec",
    "FusedMHCBundle": "spec",
    "MoEHeadTensors": "spec",
    "MoEBodyTensors": "spec",
    "FusedMoEBundle": "spec",
    "R21FrontBundle": "spec",
    "ConsumerShortFrontBundle": "spec",
    "FusedLayerResult": "spec",
    "compile_fused_decode_layer": "compose",
    "fused_decode_layer": "compose",
    "run_initial_hc_pre_norm": "hc_pre_norm",
    "run_hc_boot": "hc_pre_norm",
    "run_gate_hc_tail_collapse": "hc_pre_norm",
    "run_mhc_into": "mhc",
}
__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"{__name__} has no attribute {name!r}")
    value = getattr(import_module(f".{module}", __name__), name)
    globals()[name] = value
    return value
