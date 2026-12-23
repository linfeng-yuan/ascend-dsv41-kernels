"""Single-request TP8 speculative decoding with explicit tensor ownership."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .adapters import (
        prepare_markov_weights_cached,
        try_project_draft_context,
        try_run_rejection_prefix,
        try_store_draft_context_kv,
        try_tp8_lmhead_projection,
        try_tp8_mix_lmhead_projection,
        validate_decode_graph_outputs,
        validate_mx_linear_tensors,
        weight_identity,
    )
    from .draft_context import pack_draft_fc, run_draft_context_fused
    from .draft_embed_hc import run_draft_embedding_hc5
    from .dspark_glue import (
        aux_mean,
        collapse_hc,
        collapse_with_aux,
        draft_counts,
        init_hc,
        post_collapse_hc,
        run_dspark_glue,
        write_padding,
    )
    from .lmhead import pack_draft_mxfp8, pack_lmhead, run_tp8_lmhead
    from .lmhead_mix import compile_mix_lmhead, run_tp8_mix_lmhead
    from .markov import pack_markov_weight, run_swa_plan5, run_tp8_dspark_markov_chain
    from .rejection_sampler import run_rejection_prefix
    from .step_staging import DraftStage, run_opt41_draft_staging, run_opt41_target_staging
    from .verify import TP8VerifyRunner, VerifyOutput, restore_draft_cache, run_tp8_verify_and_sample

__all__ = [
    "pack_lmhead",
    "pack_draft_mxfp8",
    "run_tp8_lmhead",
    "compile_mix_lmhead",
    "run_tp8_mix_lmhead",
    "run_draft_embedding_hc5",
    "run_draft_context_fused",
    "pack_draft_fc",
    "pack_markov_weight",
    "run_tp8_dspark_markov_chain",
    "run_swa_plan5",
    "TP8VerifyRunner",
    "VerifyOutput",
    "run_tp8_verify_and_sample",
    "restore_draft_cache",
    "run_rejection_prefix",
    "DraftStage",
    "run_opt41_target_staging",
    "run_opt41_draft_staging",
    "run_dspark_glue",
    "collapse_hc",
    "init_hc",
    "post_collapse_hc",
    "aux_mean",
    "collapse_with_aux",
    "draft_counts",
    "write_padding",
    "weight_identity",
    "try_tp8_lmhead_projection",
    "try_tp8_mix_lmhead_projection",
    "validate_mx_linear_tensors",
    "try_project_draft_context",
    "try_store_draft_context_kv",
    "prepare_markov_weights_cached",
    "try_run_rejection_prefix",
    "validate_decode_graph_outputs",
]


def __getattr__(name: str) -> Any:
    if name in (
        "pack_lmhead",
        "pack_draft_mxfp8",
        "run_tp8_lmhead",
    ):
        return getattr(import_module(".lmhead", __name__), name)
    if name in ("compile_mix_lmhead", "run_tp8_mix_lmhead"):
        return getattr(import_module(".lmhead_mix", __name__), name)
    if name in ("run_draft_embedding_hc5",):
        return getattr(import_module(".draft_embed_hc", __name__), name)
    if name in (
        "run_draft_context_fused",
        "pack_draft_fc",
    ):
        return getattr(import_module(".draft_context", __name__), name)
    if name in (
        "pack_markov_weight",
        "run_tp8_dspark_markov_chain",
        "run_swa_plan5",
    ):
        return getattr(import_module(".markov", __name__), name)
    if name in (
        "TP8VerifyRunner",
        "VerifyOutput",
        "run_tp8_verify_and_sample",
        "restore_draft_cache",
    ):
        return getattr(import_module(".verify", __name__), name)
    if name == "run_rejection_prefix":
        return getattr(import_module(".rejection_sampler", __name__), name)
    if name in (
        "DraftStage",
        "run_opt41_target_staging",
        "run_opt41_draft_staging",
    ):
        return getattr(import_module(".step_staging", __name__), name)
    if name in (
        "run_dspark_glue",
        "collapse_hc",
        "init_hc",
        "post_collapse_hc",
        "aux_mean",
        "collapse_with_aux",
        "draft_counts",
        "write_padding",
    ):
        return getattr(import_module(".dspark_glue", __name__), name)
    if name in (
        "weight_identity",
        "try_tp8_lmhead_projection",
        "try_tp8_mix_lmhead_projection",
        "validate_mx_linear_tensors",
        "try_project_draft_context",
        "try_store_draft_context_kv",
        "prepare_markov_weights_cached",
        "try_run_rejection_prefix",
        "validate_decode_graph_outputs",
    ):
        return getattr(import_module(".adapters", __name__), name)
    raise AttributeError(name)
