# SPDX-License-Identifier: Apache-2.0
"""High-level tensor adapters for DeepSeek-V4.1 fused decode layers and mHC boundaries."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from .spec import (
    BackEndKind,
    ConsumerShortFrontBundle,
    FrontEndKind,
    FusedAttentionBundle,
    FusedLayerSpec,
    FusedMHCBundle,
    FusedMoEBundle,
    MHCInputs,
    MHCOutputs,
    MLATensors,
    MoEBodyTensors,
    MoEHeadTensors,
    R21FrontBundle,
    W4AInputs,
)

_WARMED_FUSED_SPECS: set[Any] = set()


def make_mhc_outputs(x: torch.Tensor, *, next_layer: bool) -> MHCOutputs:
    """Allocate output buffers for current or next-layer mHC epilogue."""
    rows = x.shape[0]
    return MHCOutputs(
        x.new_empty((rows, 4, 5120)),
        x.new_empty((rows, 4), dtype=torch.float32),
        x.new_empty((rows, 4), dtype=torch.float32),
        x.new_empty((rows, 4, 4), dtype=torch.float32),
        x.new_empty((rows, 5120)),
        x.new_empty((rows, 5120), dtype=torch.float8_e4m3fn),
        x.new_empty((80 * rows * 2,) if next_layer else (rows, 160), dtype=torch.uint8),
    )


def initial_hc_pre_norm(
    residual: torch.Tensor,
    pre_mix: torch.Tensor,
    projection: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    gamma: torch.Tensor,
    norm_eps: float,
    hc_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Validate and run initial HcPre + RMSNorm for 5 or 6 decode rows."""
    rows = residual.shape[0]
    if (
        residual.device.type != "npu"
        or residual.dtype != torch.bfloat16
        or residual.shape != (rows, 4, 5120)
        or rows not in (5, 6)
        or pre_mix is None
        or pre_mix.shape != (rows, 4)
        or pre_mix.dtype != torch.float32
        or any(t.device != residual.device or not t.is_contiguous() for t in (projection, scale, base, gamma))
        or projection.shape != (24, 20480)
        or projection.dtype != torch.float32
        or scale.shape != (3,)
        or scale.dtype != torch.float32
        or base.shape != (24,)
        or base.dtype != torch.float32
        or gamma.shape != (5120,)
        or gamma.dtype != torch.bfloat16
    ):
        return None
    output = residual.new_empty((rows, 5120))
    post = residual.new_empty((rows, 4), dtype=torch.float32)
    comb = residual.new_empty((rows, 4, 4), dtype=torch.float32)
    pre = residual.new_empty((rows, 4), dtype=torch.float32)
    from .hc_pre_norm import run_initial_hc_pre_norm

    return run_initial_hc_pre_norm(
        residual,
        pre_mix,
        projection.detach(),
        scale.detach(),
        base.detach(),
        gamma.detach(),
        float(norm_eps),
        float(hc_eps),
        output,
        post,
        comb,
        pre,
        scratch=residual.new_empty((8064,), dtype=torch.float32),
    )


def is_valid_engram_post(post_inputs: Any, device: torch.device) -> bool:
    """Return whether a deferred HcPost tuple can be fused into the 6-row Engram gate."""
    return (
        post_inputs is not None
        and post_inputs[0].shape == (6, 5120)
        and post_inputs[0].dtype == torch.bfloat16
        and post_inputs[1].shape == (6, 4)
        and post_inputs[1].dtype == torch.float32
        and post_inputs[2].shape == (6, 4, 4)
        and post_inputs[2].dtype == torch.float32
        and all(t.device == device and t.is_contiguous() for t in post_inputs)
    )


def validate_engram_gate_inputs(
    hidden: torch.Tensor,
    pre_mix: torch.Tensor,
    lookup: Any,
    mask: torch.Tensor,
    weights: tuple[torch.Tensor, ...],
) -> bool:
    """Validate 6-row Engram boundary tensors and weights before all-gather."""
    if (
        not isinstance(lookup, torch.Tensor)
        or lookup.shape != (6, 3200)
        or lookup.dtype != torch.bfloat16
        or hidden.shape != (6, 4, 5120)
        or hidden.dtype != torch.bfloat16
        or hidden.device.type != "npu"
        or mask.shape != (6,)
        or mask.dtype not in (torch.bool, torch.uint8)
        or pre_mix.shape != (6, 4)
        or pre_mix.dtype != torch.float32
    ):
        return False
    layouts = (
        ((4, 5120), torch.bfloat16),
        ((4, 5120), torch.bfloat16),
        ((24, 20480), torch.float32),
        ((3,), torch.float32),
        ((24,), torch.float32),
        ((5120,), torch.bfloat16),
    )
    if any(t.device != hidden.device or not t.is_contiguous() for t in (*weights, hidden, pre_mix, lookup, mask)):
        return False
    return not any(t.shape != s or t.dtype != d for t, (s, d) in zip(weights, layouts, strict=True))


def engram_gate_hc(
    hidden: torch.Tensor,
    pre_mix: torch.Tensor,
    kv: torch.Tensor,
    mask: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    projection: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    gamma: torch.Tensor,
    gate_eps: float,
    norm_eps: float,
    hc_eps: float,
    *,
    post_inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run fused 6-row Engram gate + HC collapse with optional preceding HcPost."""
    out = torch.empty_like(hidden)
    y = hidden.new_empty((6, 5120))
    pre = torch.empty_like(pre_mix)
    post = torch.empty_like(pre_mix)
    comb = hidden.new_empty((6, 4, 4), dtype=torch.float32)
    fp8 = hidden.new_empty((6, 5120), dtype=torch.float8_e4m3fn)
    sf = hidden.new_empty((5120,), dtype=torch.uint8)
    with_post = post_inputs is not None
    if post_inputs is not None:
        post_x, post_add, post_comb = post_inputs
    else:
        post_x, post_add, post_comb = hidden.view(24, 5120)[:6], pre_mix, comb
    from .hc_pre_norm import run_gate_hc_tail_collapse

    run_gate_hc_tail_collapse(
        hidden,
        pre_mix,
        projection.detach(),
        scale.detach(),
        base.detach(),
        gamma.detach(),
        hidden.new_empty((8064,), dtype=torch.float32),
        pre,
        post,
        comb,
        y,
        fp8,
        sf,
        kv,
        query.detach(),
        key.detach(),
        mask,
        out,
        post_x,
        post_add,
        post_comb,
        float(gate_eps),
        float(norm_eps),
        float(hc_eps),
        with_post=with_post,
    )
    return out, y, pre, post, comb, fp8, sf


def try_hc_boot(
    source: torch.Tensor,
    input_ids: torch.Tensor | None,
    weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    norm_eps: float,
    hc_eps: float,
    *,
    num_tokens: int,
    emit_qkv: bool,
    initial_mode: int,
    supplied: torch.Tensor | None = None,
    use_table: torch.Tensor | None = None,
    image_base: int = 0,
    image_count: int = 0,
):
    """Validate shapes/dtypes and run fused initial embedding/HC boot."""
    if (
        input_ids is None
        or input_ids.shape != (num_tokens,)
        or input_ids.dtype not in (torch.int32, torch.int64)
        or not input_ids.is_contiguous()
        or source.device.type != "npu"
        or input_ids.device != source.device
        or any(t.device != source.device or not t.is_contiguous() for t in weights)
        or weights[0].shape != (24, 20480)
        or weights[0].dtype != torch.float32
        or weights[1].shape != (3,)
        or weights[1].dtype != torch.float32
        or weights[2].shape != (24,)
        or weights[2].dtype != torch.float32
        or weights[3].shape != (5120,)
        or weights[3].dtype != torch.bfloat16
    ):
        return None
    from .hc_pre_norm import run_hc_boot

    return run_hc_boot(
        source.detach(),
        input_ids,
        *(w.detach() for w in weights),
        float(norm_eps),
        float(hc_eps),
        num_tokens=num_tokens,
        emit_qkv=emit_qkv,
        initial_mode=initial_mode,
        scratch=source.new_empty((8064,), dtype=torch.float32),
        supplied=supplied,
        use_table=use_table,
        image_base=image_base,
        image_count=image_count,
    )


def bind_w4a_inputs(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    wo_a_weight: torch.Tensor,
    wo_a_scale: torch.Tensor,
    wo_b_weight: torch.Tensor,
    wo_b_scale: torch.Tensor,
    *,
    cache_owner: Any = None,
) -> W4AInputs | None:
    """Validate and NZ-cache WO_A/WO_B weights and allocate W4A scratch buffers."""
    from torch_npu import get_npu_format, npu, npu_format_cast

    rows = x.shape[0]
    weights = (wo_a_weight, wo_a_scale, wo_b_weight, wo_b_scale)
    if any(t.device != x.device for t in weights) or (
        tuple((tuple(t.shape), t.dtype) for t in weights)
        != (
            ((1, 4096, 1024), torch.float8_e4m3fn),
            ((1, 64, 1024, 2), torch.uint8),
            ((1024, 5120), torch.float8_e4m3fn),
            ((16, 5120, 2), torch.uint8),
        )
    ):
        return None
    identity = tuple((id(w), w.data_ptr(), None if w.is_inference() else w._version) for w in weights)
    cached = getattr(cache_owner, "_fused_wo_weights", None) if cache_owner is not None else None
    if cached is None or cached[0] != identity:
        if npu.is_current_stream_capturing():
            return None
        converted = tuple(
            (w.detach() if get_npu_format(w) == 29 else npu_format_cast(w.detach(), 29))
            if index in (0, 2)
            else w.detach().contiguous()
            for index, w in enumerate(weights)
        )
        cached = (identity, converted)
        if cache_owner is not None:
            cache_owner._fused_wo_weights = cached
    return W4AInputs(
        x.new_empty((rows, 8, 512)),
        cos.reshape(rows, 64),
        sin.reshape(rows, 64),
        *cached[1],
        x.new_empty((16, 4096), dtype=torch.float8_e4m3fn),
        x.new_empty((16, 128), dtype=torch.uint8),
        x.new_empty((rows, 1024)),
        x.new_empty((16, 1024), dtype=torch.float8_e4m3fn),
        x.new_empty((16, 32), dtype=torch.uint8),
    )


def validate_mhc_tensors(
    rows: int,
    device: torch.device,
    residual: torch.Tensor,
    pre: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    cur_weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    next_weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> bool:
    """Return True when residual, mHC mixes, and layer weights match kernel expectations."""
    groups: tuple[tuple[torch.Tensor, tuple[int, ...], torch.dtype], ...] = (
        (residual, (rows, 4, 5120), torch.bfloat16),
        (pre, (rows, 4), torch.float32),
        (post, (rows, 4), torch.float32),
        (comb, (rows, 4, 4), torch.float32),
        (cur_weights[0], (24, 20480), torch.float32),
        (cur_weights[1], (3,), torch.float32),
        (cur_weights[2], (24,), torch.float32),
        (cur_weights[3], (5120,), torch.bfloat16),
    )
    if next_weights is not None:
        groups += (
            (next_weights[0], (24, 20480), torch.float32),
            (next_weights[1], (3,), torch.float32),
            (next_weights[2], (24,), torch.float32),
            (next_weights[3], (5120,), torch.bfloat16),
        )
    return not any(
        t.shape != shape or t.dtype != dtype or t.device != device or not t.is_contiguous()
        for t, shape, dtype in groups
    )


def prepare_fused_layer_launch(
    *,
    rows: int,
    kind: str,
    ratio: int,
    plan: torch.Tensor,
    original_cache: torch.Tensor,
    compressed_cache: torch.Tensor | None,
    ori_sparse_indices: torch.Tensor | None,
    ori_topk_length: torch.Tensor | None,
    swa_block_table: torch.Tensor,
    swa_query_start_loc: torch.Tensor,
    cmp_indices: torch.Tensor | None,
    cmp_lengths: torch.Tensor | None,
    cmp_table: torch.Tensor | None,
    attn_sink: torch.Tensor,
    softmax_scale: float,
    args: tuple[Any, ...],
    stride: int,
    residual: torch.Tensor,
    pre: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    cur_mhc_weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    cur_eps: tuple[float, float],
    next_mhc_weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None,
    next_eps: tuple[float, float] | None,
    consumer_info: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor, int | None]
    | None = None,
    fuse_boundary_moe: bool = False,
) -> tuple[FusedLayerSpec, MLATensors, MHCInputs, MHCInputs | None, Any] | None:
    """Validate fused-layer tensors/caches and construct kernel spec and operand bundles."""
    ori_width = 256 if rows == 5 else 128
    if (
        ori_sparse_indices is None
        or ori_sparse_indices.shape != (rows, 1, ori_width)
        or ori_topk_length is None
        or ori_topk_length.shape != (rows, 1)
        or swa_query_start_loc.shape != (2,)
        or swa_block_table.dtype != torch.int32
        or swa_block_table.ndim != 2
        or not 0 < swa_block_table.shape[1] <= 8192
        or not validate_mhc_tensors(rows, residual.device, residual, pre, post, comb, cur_mhc_weights, next_mhc_weights)
    ):
        return None
    if ratio:
        if (
            cmp_indices is None
            or cmp_lengths is None
            or cmp_table is None
            or cmp_table.dtype != torch.int32
            or cmp_table.ndim != 2
            or not 0 < cmp_table.shape[1] <= 8192
        ):
            return None
        cmp_indices = cmp_indices[:6].view(6, 1, 512)
        cmp_lengths = cmp_lengths[:6]
        if cmp_lengths.shape != (6, 1):
            return None
    for cache, row_width in ((original_cache, 544), (compressed_cache, 320)):
        if cache is not None and (
            cache.dtype != torch.uint8
            or cache.ndim != 4
            or cache.shape[0] == 0
            or cache.shape[1] not in (64, 128, 256)
            or cache.shape[2:] != (1, row_width)
            or cache.stride()[1:] != (row_width, row_width, 1)
            or cache.stride(0) < cache.shape[1] * row_width
            or cache.stride(0) % 32
            or ((cache.shape[0] - 1) * cache.stride(0) + (cache.shape[1] - 1) * row_width) // 32 >= 2**31
        ):
            return None
    front: Any = None
    pages = pitch = capacity = 0
    position_dtype = torch.int64
    projection = R21FrontBundle(*args)
    if kind == "r21_mla":
        front = projection
    elif kind == "consumer_short":
        if consumer_info is None or cmp_indices is None or cmp_lengths is None:
            return None
        key, positions, query_start_loc, used, index_table, upper = consumer_info
        if (
            used is None
            or used.dtype != torch.int32
            or used.shape != (1,)
            or query_start_loc.shape != (2,)
            or positions.dtype not in (torch.int32, torch.int64)
            or key.ndim != 4
            or key.shape[1:] != (128, 1, 64)
        ):
            return None
        pages, pitch, capacity = key.shape[0], key.stride(0), index_table.shape[1]
        position_dtype = positions.dtype
        front = ConsumerShortFrontBundle(
            projection, positions, query_start_loc, used, cmp_indices.view(6, 512), cmp_lengths.view(6), upper
        )
    from ..attention import allocate_fused_mla_workspace

    workspace, addresses = allocate_fused_mla_workspace(plan, num_tokens=rows, swa_only=not ratio)
    mla = MLATensors(
        args[17].view(rows, 8, 512) if kind != "consumer_short" else None,
        original_cache,
        ori_sparse_indices,
        swa_block_table,
        ori_topk_length,
        attn_sink.detach().float().contiguous(),
        swa_query_start_loc,
        plan,
        workspace,
        compressed_cache,
        cmp_indices,
        cmp_table,
        cmp_lengths,
        float(softmax_scale),
        0,
        addresses,
    )
    current = MHCInputs(
        residual, pre, post, comb, *(w.detach() for w in cur_mhc_weights), float(cur_eps[0]), float(cur_eps[1])
    )
    w4a_only = next_mhc_weights is None or next_eps is None
    boundary_n1 = w4a_only and fuse_boundary_moe
    spec = FusedLayerSpec(
        rows,
        FrontEndKind(kind),
        BackEndKind.W4A_N1_FULL if (not w4a_only or boundary_n1) else BackEndKind.W4A_ONLY,
        not ratio,
        quant_mode=0 if rows == 5 else 1,
        projection_stride=stride,
        w4b_mhc_mode=-1 if w4a_only else 2,
        w4b_gsf_stride=rows,
        consumer_pages=pages,
        consumer_pitch=pitch,
        consumer_capacity=capacity,
        consumer_dtype=position_dtype,
    )
    following = (
        (current if boundary_n1 else None)
        if w4a_only
        else MHCInputs(
            residual,
            pre,
            post,
            comb,
            *(w.detach() for w in next_mhc_weights),
            float(next_eps[0]),
            float(next_eps[1]),
        )
    )
    return spec, mla, current, following, front


def launch_fused_layer(
    spec: Any,
    window: Any,
    w4a: W4AInputs,
    mla: Any,
    current_mhc: MHCInputs,
    next_mhc: MHCInputs | None,
    moe_weights: Any,
    front: Any,
    x: torch.Tensor,
    *,
    cpu_group: Any = None,
    return_expert_output: bool = False,
) -> tuple[MHCOutputs, MHCOutputs | None] | tuple[MHCOutputs, MHCOutputs | None, torch.Tensor | None]:
    """Allocate fused-layer scratch, warm-compile on first non-capturing call, and launch."""
    y = make_mhc_outputs(x, next_layer=False)
    mhc = FusedMHCBundle(current_mhc, y, x.new_empty((37120,), dtype=torch.float32))
    moe = None
    next_out = None
    if spec.back_end is not BackEndKind.W4A_ONLY:
        assert next_mhc is not None
        rows = spec.num_tokens
        experts = 128 if rows == 5 else 384
        routes = 15 if rows == 5 else 36
        slices = spec.fp4_moe.slices
        next_out = make_mhc_outputs(x, next_layer=True)
        resolved_next_mhc = MHCInputs(
            y.residual,
            y.pre,
            y.post,
            y.comb,
            next_mhc.projection,
            next_mhc.scale,
            next_mhc.base,
            next_mhc.gamma,
            next_mhc.norm_eps,
            next_mhc.hc_eps,
        )
        head = MoEHeadTensors(
            moe_weights.gate,
            moe_weights.text_bias,
            moe_weights.visual_bias,
            moe_weights.image_mask,
            moe_weights.shared_up,
            moe_weights.shared_up_scale,
            moe_weights.multiplier,
            x.new_empty((rows, 8 * experts), dtype=torch.float32),
            x.new_empty((routes,), dtype=torch.int64),
            x.new_empty((routes,), dtype=torch.float32),
            x.new_empty((128,), dtype=torch.int32),
            x.new_empty((rows * slices, 2560), dtype=torch.uint8),
            x.new_empty((rows * slices, 160), dtype=torch.uint8),
            x.new_empty((4 * rows, 576), dtype=torch.float32),
        )
        body = MoEBodyTensors(
            moe_weights.w13,
            moe_weights.s13,
            x.new_empty((routes * rows * slices, 576)),
            x.new_empty((routes * 16, 160), dtype=torch.uint8),
            x.new_empty((routes * 16, 32), dtype=torch.uint8),
            moe_weights.w2,
            moe_weights.s2,
            x.new_empty((4 * rows, 5120)),
            x.new_empty((rows, 320), dtype=torch.uint8),
            x.new_empty((rows, 10), dtype=torch.uint8),
            moe_weights.shared_down,
            moe_weights.shared_down_scale,
            x.new_empty((rows, 5120)),
            x.new_empty((rows, 5120)),
        )
        moe = FusedMoEBundle(head, body, resolved_next_mhc, next_out)
    from . import compile_fused_decode_layer, fused_decode_layer

    if (
        spec not in _WARMED_FUSED_SPECS
        and cpu_group is not None
        and torch.distributed.is_initialized()
        and not torch.npu.is_current_stream_capturing()
    ):
        compile_fused_decode_layer(spec)
        torch.distributed.barrier(group=cpu_group)
        _WARMED_FUSED_SPECS.add(spec)
    res = fused_decode_layer(spec, window, FusedAttentionBundle(w4a, mla), mhc, moe, front)
    if return_expert_output:
        return y, res.next_mhc, res.expert_output
    return y, res.next_mhc


@dataclass(frozen=True, slots=True)
class C1ConsumerGroupContext:
    """Shared C1 source cache and candidate buffers for inline L24/28/32/36 consumers."""

    key: torch.Tensor
    key_scales: torch.Tensor
    table: torch.Tensor
    positions: torch.Tensor
    used: torch.Tensor
    candidates: torch.Tensor
    counts: torch.Tensor


def build_fused_group_descriptor(
    layer_entries: list[tuple[W4AInputs, MLATensors, MHCInputs, MHCInputs, Any, R21FrontBundle]],
    device: torch.device,
    *,
    stage1_kinds: list[int] | tuple[int, ...] | None = None,
    consumer_weights: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None] | None = None,
) -> torch.Tensor:
    """Pack static per-layer weight & KV-cache pointers into an immutable [N, 34] or [N, 38] int64 GM table."""
    from .group_compose import (
        CONSUMER_DESC_COLS,
        DESC_BS,
        DESC_BS2,
        DESC_COLS,
        DESC_FN,
        DESC_FN2,
        DESC_GAMMA,
        DESC_GAMMA2,
        DESC_IQ_NZ,
        DESC_IQ_SF,
        DESC_IW_NZ,
        DESC_KV_GAMMA,
        DESC_N1_A,
        DESC_N1_GW,
        DESC_N1_SA,
        DESC_N1_TEXT,
        DESC_N1_VISUAL,
        DESC_ORI,
        DESC_ORI_STRIDE,
        DESC_ORI_TABLE,
        DESC_P_SLOTS,
        DESC_Q_GAMMA,
        DESC_S2,
        DESC_S13,
        DESC_SA,
        DESC_SB,
        DESC_SC,
        DESC_SC2,
        DESC_SINKS,
        DESC_STAGE1_KIND,
        DESC_SZ,
        DESC_W2,
        DESC_W13,
        DESC_WA,
        DESC_WB,
        DESC_WQB,
        DESC_WQB_SF,
        DESC_WQKV,
        DESC_WQKV_SF,
        DESC_Z,
    )

    has_c1 = stage1_kinds is not None
    if has_c1 and len(stage1_kinds) != len(layer_entries):
        raise ValueError("stage1_kinds length must match layer_entries")
    if consumer_weights is not None and len(consumer_weights) != len(layer_entries):
        raise ValueError("consumer_weights length must match layer_entries")
    ncols = CONSUMER_DESC_COLS if has_c1 else DESC_COLS
    rows = []
    for idx, (w4a, mla, cur_mhc, nxt_mhc, moe, front) in enumerate(layer_entries):
        row = [0] * ncols
        row[DESC_WQKV] = front.qkv_weight.data_ptr()
        row[DESC_WQKV_SF] = front.qkv_scale.data_ptr()
        row[DESC_Q_GAMMA] = front.q_gamma.data_ptr()
        row[DESC_KV_GAMMA] = front.kv_gamma.data_ptr()
        row[DESC_WQB] = front.qb_weight.data_ptr()
        row[DESC_WQB_SF] = front.qb_scale.data_ptr()
        row[DESC_ORI] = mla.ori_kv.data_ptr()
        row[DESC_ORI_STRIDE] = int(mla.ori_kv.stride(0))
        row[DESC_ORI_TABLE] = mla.ori_table.data_ptr()
        row[DESC_P_SLOTS] = front.slots.data_ptr()
        row[DESC_SINKS] = mla.sinks.data_ptr()
        row[DESC_WA] = w4a.woa.data_ptr()
        row[DESC_SA] = w4a.woa_scale.data_ptr()
        row[DESC_WB] = w4a.wob.data_ptr()
        row[DESC_SB] = w4a.wob_scale.data_ptr()
        row[DESC_FN] = cur_mhc.projection.data_ptr()
        row[DESC_SC] = cur_mhc.scale.data_ptr()
        row[DESC_BS] = cur_mhc.base.data_ptr()
        row[DESC_GAMMA] = cur_mhc.gamma.data_ptr()
        row[DESC_N1_GW] = moe.gate.data_ptr()
        row[DESC_N1_TEXT] = moe.text_bias.data_ptr()
        row[DESC_N1_VISUAL] = moe.visual_bias.data_ptr()
        row[DESC_N1_A] = moe.shared_up.data_ptr()
        row[DESC_N1_SA] = moe.shared_up_scale.data_ptr()
        row[DESC_W13] = moe.w13.data_ptr()
        row[DESC_S13] = moe.s13.data_ptr()
        row[DESC_W2] = moe.w2.data_ptr()
        row[DESC_S2] = moe.s2.data_ptr()
        row[DESC_Z] = moe.shared_down.data_ptr()
        row[DESC_SZ] = moe.shared_down_scale.data_ptr()
        nxt = nxt_mhc if nxt_mhc is not None else cur_mhc
        row[DESC_FN2] = nxt.projection.data_ptr()
        row[DESC_SC2] = nxt.scale.data_ptr()
        row[DESC_BS2] = nxt.base.data_ptr()
        row[DESC_GAMMA2] = nxt.gamma.data_ptr()
        if has_c1:
            row[DESC_STAGE1_KIND] = int(stage1_kinds[idx])
            if consumer_weights is not None and consumer_weights[idx] is not None:
                iq_nz, iq_sf, iw_nz = consumer_weights[idx]
                row[DESC_IQ_NZ] = iq_nz.data_ptr()
                row[DESC_IQ_SF] = iq_sf.data_ptr()
                row[DESC_IW_NZ] = iw_nz.data_ptr()
        rows.append(row)
    return torch.tensor(rows, dtype=torch.int64, device=device)


def launch_fused_decode_group(
    group_spec: Any,
    desc_gm: torch.Tensor,
    n_layers: int,
    window: Any,
    head_w4a: W4AInputs,
    head_mla: MLATensors,
    head_mhc: MHCInputs,
    head_next_eps: tuple[float, float],
    head_moe_weights: Any,
    head_front: R21FrontBundle,
    x: torch.Tensor,
    *,
    cpu_group: Any = None,
    consumer_context: C1ConsumerGroupContext | None = None,
) -> tuple[MHCOutputs, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Launch Track F multi-layer persistent decode superkernel for N >= 2 consecutive layers.

    Returns ``(next_out, last_y_pre, res_ping, res_pong)`` where ``res_ping`` and
    ``res_pong`` hold the intermediate residuals entering layer 1 and layer 2 (used
    directly by ``aux_hidden_states`` for the 3-layer ``L36..L38`` group).
    """
    from .._internal.core_grid import stream_grid
    from ..attention.qsmla_n8 import fused_mla_workspace_bytes
    from ..comm import wait_for_ubmem_producer
    from .group_compose import CONSUMER_DESC_COLS, DESC_COLS, compile_fused_decode_group

    grid = stream_grid(torch.npu.current_stream(x.device))
    if (
        (group_spec, grid) not in _WARMED_FUSED_SPECS
        and cpu_group is not None
        and torch.distributed.is_initialized()
        and not torch.npu.is_current_stream_capturing()
    ):
        compile_fused_decode_group(group_spec, grid)
        torch.distributed.barrier(group=cpu_group)
        _WARMED_FUSED_SPECS.add((group_spec, grid))

    expected_cols = CONSUMER_DESC_COLS if group_spec.inline_c1_consumer else DESC_COLS
    if desc_gm.dtype != torch.int64 or desc_gm.ndim != 2 or desc_gm.shape[1] != expected_cols:
        raise ValueError(f"Track F requires int64 descriptors with {expected_cols} columns")
    if group_spec.inline_c1_consumer and consumer_context is None:
        raise ValueError("inline_c1_consumer requires consumer_context")
    if not 1 <= n_layers <= desc_gm.shape[0] or desc_gm.device != x.device or not desc_gm.is_contiguous():
        raise ValueError("Invalid Track F descriptor storage or layer count")
    rows = group_spec.layer_spec.num_tokens
    has_cmp = not group_spec.layer_spec.swa_only
    ws_bytes, address_bytes = fused_mla_workspace_bytes(rows, not has_cmp, grid)
    if head_mla.workspace.numel() != ws_bytes or head_mla.address_workspace.numel() < address_bytes:
        raise ValueError("Track F requires the resident grid's MLA workspace and address table")
    experts = 128 if rows == 5 else 384
    routes = 15 if rows == 5 else 36
    slices = group_spec.layer_spec.fp4_moe.slices
    mhc_scr = x.new_empty((37120,), dtype=torch.float32)
    nres = x.new_empty((rows, 4, 5120))
    npre = x.new_empty((rows, 4), dtype=torch.float32)
    npost = x.new_empty((rows, 4), dtype=torch.float32)
    ncomb = x.new_empty((rows, 4, 4), dtype=torch.float32)
    ybf = x.new_empty((rows, 5120))
    yfp8 = x.new_empty((rows, 5120), dtype=torch.float8_e4m3fn)
    ysf = x.new_empty((rows, 160), dtype=torch.uint8)
    n1_logits = x.new_empty((rows, 8 * experts), dtype=torch.float32)
    n1_ids = x.new_empty((routes,), dtype=torch.int64)
    n1_prob = x.new_empty((routes,), dtype=torch.float32)
    n1_meta = x.new_empty((128,), dtype=torch.int32)
    n1_xfp4 = x.new_empty((rows * slices, 2560), dtype=torch.uint8)
    n1_sxfp4 = x.new_empty((rows * slices, 160), dtype=torch.uint8)
    n1_gu_s = x.new_empty((4 * rows, 576), dtype=torch.float32)
    gu4 = x.new_empty((routes * rows * slices, 576))
    q4 = x.new_empty((routes * 16, 160), dtype=torch.uint8)
    sf4 = x.new_empty((routes * 16, 32), dtype=torch.uint8)
    part24 = x.new_empty((4 * rows, 5120))
    q_s = x.new_empty((rows, 320), dtype=torch.uint8)
    sf_s = x.new_empty((rows, 10), dtype=torch.uint8)
    shared = x.new_empty((rows, 5120))
    moe_out = x.new_empty((rows, 5120))
    next_y = x.new_empty((rows, 5120))
    res_ping = x.new_empty((rows, 4, 5120))
    res_pong = x.new_empty((rows, 4, 5120))
    out_res = x.new_empty((rows, 4, 5120))

    if group_spec.head_mla_only:
        px = x.new_empty((rows, 5120), dtype=torch.float8_e4m3fn)
        px_sf = x.new_empty((80 * rows * 2,), dtype=torch.uint8)
        assert head_mla.query is not None
        head_query = head_mla.query
    else:
        px = head_front.activation
        px_sf = head_front.activation_scale
        head_query = head_front.query.view(rows, 8, 512)

    if has_cmp:
        assert head_mla.cmp_kv is not None
        assert head_mla.cmp_indices is not None
        assert head_mla.cmp_table is not None
        assert head_mla.cmp_lengths is not None

    wait_for_ubmem_producer()
    call_args: list[Any] = [
        head_w4a.attention,
        head_w4a.cosine,
        head_w4a.sine,
        head_w4a.rope_quant,
        head_w4a.rope_scale,
        head_w4a.scale_staging,
        head_w4a.woa_quant,
        head_w4a.woa_quant_scale,
        window.window,
        window.rank,
        head_mhc.pre,
        head_mhc.post,
        head_mhc.comb,
        mhc_scr,
        nres,
        npre,
        npost,
        ncomb,
        ybf,
        yfp8,
        ysf,
        float(head_mhc.norm_eps),
        float(head_mhc.hc_eps),
        head_moe_weights.image_mask,
        float(head_moe_weights.multiplier),
        n1_logits,
        n1_ids,
        n1_prob,
        n1_meta,
        n1_xfp4,
        n1_sxfp4,
        n1_gu_s,
        gu4,
        q4,
        sf4,
        part24,
        q_s,
        sf_s,
        shared,
        moe_out,
        next_y,
        px,
        px_sf,
        float(head_next_eps[0]),
        float(head_next_eps[1]),
        head_query,
        head_mla.ori_kv,
        head_mla.ori_indices,
        head_mla.ori_table,
        head_mla.ori_lengths,
        head_mla.cu,
        head_mla.metadata,
        head_mla.workspace,
    ]
    if has_cmp:
        call_args.extend((head_mla.cmp_kv, head_mla.cmp_indices, head_mla.cmp_table, head_mla.cmp_lengths))
    call_args.extend(
        (
            float(head_mla.scale),
            int(head_mla.batch_consistency),
            head_mla.address_workspace,
            head_front.cosine,
            head_front.sine,
            head_front.slots,
            head_front.cache,
            head_front.combined,
            head_front.scale_staging,
            head_front.quantized_q,
            head_front.q_scale,
            head_front.normalized_q,
            head_front.query,
            int(head_front.gap_units),
            float(head_front.q_eps),
            float(head_front.kv_eps),
            desc_gm,
            int(n_layers),
            head_mhc.residual.data_ptr(),
            res_ping.data_ptr(),
            res_pong.data_ptr(),
            out_res.data_ptr(),
            head_query.data_ptr(),
            head_front.query.data_ptr(),
        )
    )
    if group_spec.inline_c1_consumer:
        assert consumer_context is not None
        c1_w_part = x.new_empty((16 * rows, 32), dtype=torch.float32)
        c1_iq_out = x.new_empty((rows, 2048), dtype=torch.uint8)
        c1_is_out = x.new_empty((rows, 128), dtype=torch.uint8)
        c1_iw_out = x.new_empty((rows, 32), dtype=torch.float32)
        c1_scores = x.new_empty((rows, 32768), dtype=torch.uint16)
        c1_gather = x.new_empty((rows * 128, 8704), dtype=torch.uint8)
        c1_qk_gm = x.new_empty((2, 32, 64, 128), dtype=torch.bfloat16)
        call_args.extend(
            (
                c1_w_part,
                c1_iq_out,
                c1_is_out,
                c1_iw_out,
                consumer_context.key.flatten(1),
                consumer_context.key_scales.flatten(1),
                consumer_context.table,
                consumer_context.positions,
                consumer_context.used,
                consumer_context.candidates.view(rows, 2048),
                consumer_context.counts,
                c1_scores,
                c1_gather,
                c1_qk_gm,
            )
        )
    compile_fused_decode_group(group_spec, grid)(*call_args)
    if group_spec.tail_boundary_moe:
        tail_y = MHCOutputs(nres, npre, npost, ncomb, ybf, yfp8, ysf)
        return tail_y, moe_out, res_ping, res_pong, out_res
    next_out = MHCOutputs(out_res, head_mhc.pre, head_mhc.post, head_mhc.comb, next_y, px, px_sf)
    return next_out, npre, res_ping, res_pong


def bind_c1_consumer_context(
    slots: list[tuple[Any, Any, Any, Any, Any] | None],
    positions: torch.Tensor,
    head_cu: torch.Tensor | None = None,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None], tuple[Any, ...], C1ConsumerGroupContext, int] | None:
    """Validate and bind shared C1 consumer cache/weights for inline Track F M1 (32K/256-page fast path)."""
    consumer_weights: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None] = [None] * len(slots)
    weight_ids: list[tuple[int, int, int] | None] = [None] * len(slots)
    c1_ctx: C1ConsumerGroupContext | None = None
    c1_meta_id: int | None = None
    for idx, slot in enumerate(slots):
        if slot is None:
            continue
        cache, read, shared, weights, qli_meta = slot
        tensors = (shared.candidates, shared.candidate_lengths, shared.topk_indices, shared.topk_lengths)
        if (
            qli_meta is None
            or weights is None
            or any(t is None for t in tensors)
            or len(cache) < 2
            or cache[0].ndim < 2
            or cache[0].stride(0) != cache[1].stride(0)
            or read.block_table.ndim != 2
            or read.block_table.shape[1] > 8208
            or (head_cu is not None and read.query_start_loc.data_ptr() != head_cu.data_ptr())
        ):
            return None
        consumer_weights[idx] = weights
        weight_ids[idx] = (weights[0].data_ptr(), weights[1].data_ptr(), weights[2].data_ptr())
        if c1_ctx is None:
            c1_ctx = C1ConsumerGroupContext(
                key=cache[0],
                key_scales=cache[1],
                table=read.block_table,
                positions=positions[:6],
                used=read.cache_seq_lens,
                candidates=shared.candidates[:6],
                counts=shared.candidate_lengths[:6],
            )
            c1_meta_id = id(qli_meta)
        elif (
            cache[0].data_ptr() != c1_ctx.key.data_ptr()
            or cache[1].data_ptr() != c1_ctx.key_scales.data_ptr()
            or read.block_table.data_ptr() != c1_ctx.table.data_ptr()
            or shared.candidates.data_ptr() != c1_ctx.candidates.data_ptr()
        ):
            return None
    if c1_ctx is None or c1_meta_id is None:
        return None
    return consumer_weights, tuple(weight_ids), c1_ctx, c1_meta_id
