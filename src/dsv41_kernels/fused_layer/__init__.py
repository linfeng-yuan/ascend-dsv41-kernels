# SPDX-License-Identifier: Apache-2.0
"""Public DeepSeek-V4.1 kernel entry points, loaded when selected."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .adapters import bind_c1_consumer_context as bind_c1_consumer_context
    from .adapters import bind_w4a_inputs as bind_w4a_inputs
    from .adapters import C1ConsumerGroupContext as C1ConsumerGroupContext
    from .adapters import build_fused_group_descriptor as build_fused_group_descriptor
    from .adapters import engram_gate_hc as engram_gate_hc
    from .adapters import initial_hc_pre_norm as initial_hc_pre_norm
    from .adapters import is_valid_engram_post as is_valid_engram_post
    from .adapters import launch_fused_decode_group as launch_fused_decode_group
    from .adapters import launch_fused_layer as launch_fused_layer
    from .adapters import make_mhc_outputs as make_mhc_outputs
    from .adapters import prepare_fused_layer_launch as prepare_fused_layer_launch
    from .adapters import try_hc_boot as try_hc_boot
    from .adapters import validate_engram_gate_inputs as validate_engram_gate_inputs
    from .adapters import validate_mhc_tensors as validate_mhc_tensors
    from .compose import compile_fused_decode_layer as compile_fused_decode_layer
    from .compose import fused_decode_layer as fused_decode_layer
    from .group_compose import FusedGroupSpec as FusedGroupSpec
    from .group_compose import compile_fused_decode_group as compile_fused_decode_group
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
    "FusedGroupSpec": "group_compose",
    "compile_fused_decode_group": "group_compose",
    "run_initial_hc_pre_norm": "hc_pre_norm",
    "run_hc_boot": "hc_pre_norm",
    "run_gate_hc_tail_collapse": "hc_pre_norm",
    "run_mhc_into": "mhc",
    "make_mhc_outputs": "adapters",
    "initial_hc_pre_norm": "adapters",
    "is_valid_engram_post": "adapters",
    "validate_engram_gate_inputs": "adapters",
    "engram_gate_hc": "adapters",
    "try_hc_boot": "adapters",
    "bind_w4a_inputs": "adapters",
    "validate_mhc_tensors": "adapters",
    "prepare_fused_layer_launch": "adapters",
    "launch_fused_layer": "adapters",
    "C1ConsumerGroupContext": "adapters",
    "bind_c1_consumer_context": "adapters",
    "build_fused_group_descriptor": "adapters",
    "launch_fused_decode_group": "adapters",
}
__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"{__name__} has no attribute {name!r}")
    value = getattr(import_module(f".{module}", __name__), name)
    globals()[name] = value
    return value
