# SPDX-License-Identifier: Apache-2.0
"""Public DeepSeek-V4.1 kernel entry points, loaded when selected."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .adapters import bind_c2_decode_tensors as bind_c2_decode_tensors
    from .adapters import build_opt41_replay_plan as build_opt41_replay_plan
    from .adapters import byte_plane as byte_plane
    from .adapters import can_use_qli_decode_table as can_use_qli_decode_table
    from .adapters import get_or_build_qli_table as get_or_build_qli_table
    from .adapters import native_cache_supported as native_cache_supported
    from .adapters import prepare_decode_index_weights_cached as prepare_decode_index_weights_cached
    from .adapters import prepare_decode_qkv_buffers as prepare_decode_qkv_buffers
    from .adapters import prepare_decode_qkv_weights_cached as prepare_decode_qkv_weights_cached
    from .adapters import run_draft_swa_inputs_checked as run_draft_swa_inputs_checked
    from .adapters import run_native_smla_plan_checked as run_native_smla_plan_checked
    from .adapters import run_qkv_source_consumer_checked as run_qkv_source_consumer_checked
    from .adapters import run_short_candidate_source_checked as run_short_candidate_source_checked
    from .adapters import run_source_cache_publish_checked as run_source_cache_publish_checked
    from .adapters import try_compress_c2_decode as try_compress_c2_decode
    from .adapters import try_copy_qli_plan as try_copy_qli_plan
    from .adapters import try_project_c2_t6 as try_project_c2_t6
    from .adapters import try_publish_full_index as try_publish_full_index
    from .adapters import try_run_native_qsmla as try_run_native_qsmla
    from .adapters import try_run_qsli_consumer as try_run_qsli_consumer
    from .adapters import validate_c1_source_projection as validate_c1_source_projection
    from .adapters import validate_opt41_replay_key_tensors as validate_opt41_replay_key_tensors
    from .c2_compress import project_t6 as project_t6
    from .c2_compress import run_c2_compress as run_c2_compress
    from .config import AttentionKernelConfig as AttentionKernelConfig
    from .decode_plan import build_draft_table as build_draft_table
    from .decode_plan import build_five_decode_plans as build_five_decode_plans
    from .decode_plan import build_qli_table as build_qli_table
    from .decode_plan import copy_draft_plan as copy_draft_plan
    from .decode_plan import copy_qli_plan as copy_qli_plan
    from .decode_plan import copy_qli_plan_pair as copy_qli_plan_pair
    from .decode_plan import run_decode_plan as run_decode_plan
    from .draft_swa_inputs import run_draft_swa_inputs5 as run_draft_swa_inputs5
    from .indexer_mxfp4 import quantize_mxfp4_indexer as quantize_mxfp4_indexer
    from .indexer_mxfp4 import write_mxfp4_indexer_cache as write_mxfp4_indexer_cache
    from .opt41_meta import run_opt41_attn_meta as run_opt41_attn_meta
    from .qkv_prelude import pack_qb_32aic_1d_nz as pack_qb_32aic_1d_nz
    from .qkv_prelude import pack_qkv_32aic_5chunk as pack_qkv_32aic_5chunk
    from .qkv_prelude import run_qb_rope as run_qb_rope
    from .qkv_prelude import run_qkv_prelude as run_qkv_prelude
    from .qkv_prelude import run_qnorm_mx6 as run_qnorm_mx6
    from .qkv_prelude import swa_cache_view_and_gap as swa_cache_view_and_gap
    from .qsli_decode import finish_qsli as finish_qsli
    from .qsli_decode import publish_qsli as publish_qsli
    from .qsli_decode import run_qsli_decode as run_qsli_decode
    from .qsmla_n8 import allocate_fused_mla_workspace as allocate_fused_mla_workspace
    from .qsmla_n8 import build_qsmla_n8_metadata as build_qsmla_n8_metadata
    from .qsmla_n8 import draft_mx as draft_mx
    from .qsmla_n8 import run_qsmla_n8 as run_qsmla_n8
    from .rope_rows import gather_rope_rows as gather_rope_rows
    from .source_cache import run_source_cache_publish as run_source_cache_publish
    from .source_consumer import publish_full_index as publish_full_index
    from .source_consumer import run_qkv_source_consumer as run_qkv_source_consumer
    from .source_consumer import run_source_consumer as run_source_consumer
    from .source_consumer import supports_source_consumer as supports_source_consumer
    from .swa_kv import run_ctx3_kv_write as run_ctx3_kv_write
    from .swa_kv import run_swa_kv_write as run_swa_kv_write

_EXPORTS = {
    "pack_qkv_32aic_5chunk": "qkv_prelude",
    "pack_qb_32aic_1d_nz": "qkv_prelude",
    "write_mxfp4_indexer_cache": "indexer_mxfp4",
    "supports_source_consumer": "source_consumer",
    "publish_full_index": "source_consumer",
    "build_five_decode_plans": "decode_plan",
    "build_qli_table": "decode_plan",
    "build_draft_table": "decode_plan",
    "copy_draft_plan": "decode_plan",
    "copy_qli_plan": "decode_plan",
    "copy_qli_plan_pair": "decode_plan",
    "publish_qsli": "qsli_decode",
    "finish_qsli": "qsli_decode",
    "draft_mx": "qsmla_n8",
    "swa_cache_view_and_gap": "qkv_prelude",
    "AttentionKernelConfig": "config",
    "allocate_fused_mla_workspace": "qsmla_n8",
    "build_qsmla_n8_metadata": "qsmla_n8",
    "run_qsmla_n8": "qsmla_n8",
    "run_qkv_prelude": "qkv_prelude",
    "run_qnorm_mx6": "qkv_prelude",
    "run_qb_rope": "qkv_prelude",
    "run_swa_kv_write": "swa_kv",
    "run_ctx3_kv_write": "swa_kv",
    "run_source_cache_publish": "source_cache",
    "run_qkv_source_consumer": "source_consumer",
    "run_source_consumer": "source_consumer",
    "project_t6": "c2_compress",
    "run_c2_compress": "c2_compress",
    "run_opt41_attn_meta": "opt41_meta",
    "run_decode_plan": "decode_plan",
    "run_qsli_decode": "qsli_decode",
    "gather_rope_rows": "rope_rows",
    "run_draft_swa_inputs5": "draft_swa_inputs",
    "quantize_mxfp4_indexer": "indexer_mxfp4",
    "try_project_c2_t6": "adapters",
    "prepare_decode_qkv_weights_cached": "adapters",
    "prepare_decode_index_weights_cached": "adapters",
    "prepare_decode_qkv_buffers": "adapters",
    "byte_plane": "adapters",
    "run_qkv_source_consumer_checked": "adapters",
    "run_source_cache_publish_checked": "adapters",
    "run_short_candidate_source_checked": "adapters",
    "try_publish_full_index": "adapters",
    "try_run_qsli_consumer": "adapters",
    "native_cache_supported": "adapters",
    "try_run_native_qsmla": "adapters",
    "run_draft_swa_inputs_checked": "adapters",
    "run_native_smla_plan_checked": "adapters",
    "get_or_build_qli_table": "adapters",
    "try_copy_qli_plan": "adapters",
    "bind_c2_decode_tensors": "adapters",
    "try_compress_c2_decode": "adapters",
    "validate_opt41_replay_key_tensors": "adapters",
    "build_opt41_replay_plan": "adapters",
    "can_use_qli_decode_table": "adapters",
    "validate_c1_source_projection": "adapters",
}
__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"{__name__} has no attribute {name!r}")
    value = getattr(import_module(f".{module}", __name__), name)
    globals()[name] = value
    return value
