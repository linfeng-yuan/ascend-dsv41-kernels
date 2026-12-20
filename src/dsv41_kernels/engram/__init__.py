"""Engram tensor entry points. Kernels load on first use."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .adapters import (
        validate_engram_pair_storage,
        validate_engram_wkv_weights,
        validate_six_token_hash_tensors,
    )
    from .embedding_triton import lookup_pair, run_engram_hash_and_lookup
    from .gate_triton import fused_engram_gate
    from .hash_triton import run_engram_hash
    from .layer_dsl import pack_wkv, post_quantize, project_wkv, quantize_rows, run_engram_layer_fused
    from .state_triton import gather_lookback, run_engram_state_update

__all__ = [
    "run_engram_hash_and_lookup",
    "lookup_pair",
    "run_engram_hash",
    "run_engram_state_update",
    "gather_lookback",
    "fused_engram_gate",
    "run_engram_layer_fused",
    "pack_wkv",
    "project_wkv",
    "quantize_rows",
    "post_quantize",
    "validate_engram_pair_storage",
    "validate_six_token_hash_tensors",
    "validate_engram_wkv_weights",
]


def __getattr__(name: str) -> Any:
    if name in (
        "run_engram_hash_and_lookup",
        "lookup_pair",
    ):
        return getattr(import_module(".embedding_triton", __name__), name)
    if name in ("run_engram_hash",):
        return getattr(import_module(".hash_triton", __name__), name)
    if name in (
        "run_engram_state_update",
        "gather_lookback",
    ):
        return getattr(import_module(".state_triton", __name__), name)
    if name in ("fused_engram_gate",):
        return getattr(import_module(".gate_triton", __name__), name)
    if name in (
        "run_engram_layer_fused",
        "pack_wkv",
        "project_wkv",
        "quantize_rows",
        "post_quantize",
    ):
        return getattr(import_module(".layer_dsl", __name__), name)
    if name in (
        "validate_engram_pair_storage",
        "validate_six_token_hash_tensors",
        "validate_engram_wkv_weights",
    ):
        return getattr(import_module(".adapters", __name__), name)
    raise AttributeError(name)
