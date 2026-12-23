# SPDX-License-Identifier: Apache-2.0
"""High-level pure-tensor adapters for DeepSeek-V4.1 TP8 attention kernels."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch


def _weight_identity(tensor: torch.Tensor) -> tuple[Any, ...]:
    return id(tensor), tensor.device, tensor.data_ptr(), None if tensor.is_inference() else tensor._version


def _dense_weight(weight: torch.Tensor) -> torch.Tensor:
    weight = weight.detach()
    if weight.device.type == "npu":
        import torch_npu

        if int(torch_npu.get_npu_format(weight)) not in (0, 2):
            return torch_npu.npu_format_cast(weight.view(torch.uint8), 2).view(weight.dtype)
    return weight


def try_project_c2_t6(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor | None:
    """Run 6-row BF16 C2 projection when tensor shapes and layout match."""
    if (
        x.shape == (6, 5120)
        and x.dtype == torch.bfloat16
        and x.device.type == "npu"
        and x.is_contiguous()
        and weight.shape == (1024, 5120)
        and weight.dtype == torch.bfloat16
        and weight.device == x.device
        and weight.is_contiguous()
    ):
        from . import project_t6

        return project_t6(x, weight)
    return None


def prepare_decode_qkv_weights_cached(
    weights: list[tuple[torch.Tensor, torch.Tensor]], *, cache_owner: Any = None
) -> tuple[torch.Tensor, ...] | None:
    """Validate and pack QKV + QB weights into NZ 5-chunk layout once per version."""
    from torch_npu import npu

    if any(
        weight.shape != (width, out)
        or weight.dtype != torch.float8_e4m3fn
        or scale.shape != (width // 64, out, 2)
        or scale.dtype != torch.uint8
        or scale.device != weight.device
        for (weight, scale), width, out in zip(weights, (5120, 5120, 1280), (1280, 512, 4096), strict=True)
    ):
        return None
    identity = tuple(_weight_identity(tensor) for pair in weights for tensor in pair)
    cached = getattr(cache_owner, "_decode_qkv_weights", None) if cache_owner is not None else None
    if cached is not None and cached[0] == identity:
        return cached[1]
    if npu.is_current_stream_capturing():
        return None
    from . import pack_qb_32aic_1d_nz, pack_qkv_32aic_5chunk

    matrices = [_dense_weight(weight).T for weight, _ in weights]
    qa_scale, kv_scale = (scale.detach().transpose(0, 1).flatten(1) for _, scale in weights[:2])
    combined = torch.cat([matrix.view(torch.uint8) for matrix in matrices[:2]]).view(torch.float8_e4m3fn)
    qkv = pack_qkv_32aic_5chunk(combined, torch.cat((qa_scale, kv_scale)))
    qb = pack_qb_32aic_1d_nz(matrices[2], weights[2][1].detach())
    packed = (*qkv, *qb)
    if cache_owner is not None:
        cache_owner._decode_qkv_weights = (identity, packed)
    return packed


def prepare_decode_index_weights_cached(
    weight: torch.Tensor, scale: torch.Tensor, head: torch.Tensor, *, cache_owner: Any = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Validate and pack Indexer Q-B + NZ head projection once per version."""
    import torch_npu

    if (
        weight.shape != (4096, 1280)
        or weight.dtype != torch.float8_e4m3fn
        or scale.shape != (4096, 20, 2)
        or scale.dtype != torch.uint8
        or head.shape != (32, 5120)
        or head.dtype != torch.bfloat16
        or weight.device != scale.device
        or weight.device != head.device
    ):
        return None
    identity = tuple(_weight_identity(tensor) for tensor in (weight, scale, head))
    cached = getattr(cache_owner, "_decode_index_weights", None) if cache_owner is not None else None
    if cached is not None and cached[0] == identity:
        return cached[1]
    if torch_npu.npu.is_current_stream_capturing():
        return None
    if torch_npu.get_npu_format(weight) != 29 or torch_npu.get_npu_format(head) != 29:
        return None
    from . import pack_qb_32aic_1d_nz

    packed = (*pack_qb_32aic_1d_nz(_dense_weight(weight), scale.detach().flatten(1)), head.detach())
    if cache_owner is not None:
        cache_owner._decode_index_weights = (identity, packed)
    return packed


def prepare_decode_qkv_buffers(
    hidden: torch.Tensor,
    swa_cache: torch.Tensor,
    flat_slot_mapping: torch.Tensor | None,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    q_norm_weight: torch.Tensor,
    q_norm_eps: float,
    kv_norm_weight: torch.Tensor,
    kv_norm_eps: float,
    packed_weights: tuple[torch.Tensor, ...],
    *,
    packed_input: tuple[torch.Tensor, torch.Tensor] | None = None,
    per_token_cast_fn: Callable[..., Any] | None = None,
) -> tuple[tuple[Any, ...], int] | None:
    """Validate decode QKV prelude tensors, quantize/repack activation, and allocate scratch."""
    rows = hidden.shape[0]
    if (
        rows not in (5, 6)
        or hidden.shape != (rows, 5120)
        or hidden.dtype != torch.bfloat16
        or not hidden.is_contiguous()
        or hidden.device.type != "npu"
        or flat_slot_mapping is None
        or flat_slot_mapping.shape != (rows,)
        or flat_slot_mapping.dtype != torch.int64
        or not flat_slot_mapping.is_contiguous()
        or flat_slot_mapping.device != hidden.device
        or any(
            t is None
            or t.device != hidden.device
            or t.dtype != torch.float32
            or t.numel() != rows * 64
            or not t.is_contiguous()
            for t in (cos, sin)
        )
        or any(
            w.dtype != torch.bfloat16 or w.device != hidden.device or w.shape != (width,) or not w.is_contiguous()
            for w, width in ((q_norm_weight, 1280), (kv_norm_weight, 512))
        )
    ):
        return None
    from . import draft_mx, swa_cache_view_and_gap

    cache_view = swa_cache_view_and_gap(swa_cache)
    if cache_view is None or swa_cache.device != hidden.device:
        return None
    weight, scale, qb, qb_scale = packed_weights
    if packed_input is not None:
        activation, activation_scale = packed_input
        if (
            activation.device != hidden.device
            or activation.dtype != torch.float8_e4m3fn
            or activation.ndim != 2
            or activation.shape[0] < rows
            or activation.shape[1] != 5120
            or not activation.is_contiguous()
            or activation_scale.device != hidden.device
            or activation_scale.dtype != torch.int16
            or activation_scale.ndim != 2
            or activation_scale.shape[0] < rows
            or activation_scale.shape[1] != 80
            or activation_scale.stride(0) != 1
            or activation_scale.stride(1) not in (rows, 32)
        ):
            return None
        activation = activation[:rows]
        activation_scale = activation_scale[:rows]
    elif rows == 5:
        activation, activation_scale = draft_mx(hidden)
    else:
        if per_token_cast_fn is None:
            return None
        activation, activation_scale = per_token_cast_fn(
            hidden,
            fmt="e4m3",
            num_per_channels=32,
            round_sf=True,
            use_packed_ue8m0=True,
            use_tma_aligned_col_major_sf=True,
        )
    if activation_scale.stride() not in ((1, rows), (1, 32)):
        activation_scale = activation_scale.T.contiguous().T
    stride = activation_scale.stride(1)
    scale_bytes = activation_scale.as_strided((80 * stride,), (1,)).view(torch.uint8)
    cache_bytes, gap = cache_view
    assert cos is not None and sin is not None
    return (
        activation,
        scale_bytes,
        weight,
        scale,
        q_norm_weight.detach(),
        kv_norm_weight.detach(),
        qb,
        qb_scale,
        cos.view(rows, 64),
        sin.view(rows, 64),
        flat_slot_mapping,
        cache_bytes,
        hidden.new_empty((2, rows, 1792), dtype=torch.float32),
        hidden.new_empty((rows, 64), dtype=torch.uint8),
        hidden.new_empty((rows, 1280), dtype=torch.float8_e4m3fn),
        hidden.new_empty((rows, 40), dtype=torch.uint8),
        hidden.new_empty((rows, 1280)),
        hidden.new_empty((rows, 4096)),
        gap,
        float(q_norm_eps),
        float(kv_norm_eps),
    ), stride


def byte_plane(plane: torch.Tensor, rows: int, width: int, device: torch.device) -> tuple[torch.Tensor, int] | None:
    """Validate a 4D uint8 cache plane and return a 2D strided byte view + page pitch."""
    if (
        plane.dtype != torch.uint8
        or plane.device != device
        or plane.ndim != 4
        or plane.shape[0] == 0
        or plane.shape[1:] != (rows, 1, width)
        or plane.stride()[1:] != (width, width, 1)
        or plane.stride(0) < rows * width
        or plane.stride(0) % 32
        or plane.storage_offset() % 32
    ):
        return None
    pitch = plane.stride(0)
    return plane.as_strided((plane.shape[0], rows * width), (pitch, 1)), pitch


def run_qkv_source_consumer_checked(
    args: tuple[Any, ...],
    stride: int,
    hidden: torch.Tensor,
    index_weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    cache: tuple[torch.Tensor, ...],
    block_table: torch.Tensor,
    positions: torch.Tensor,
    query_start_loc: torch.Tensor,
    cache_seq_lens: torch.Tensor,
    candidates: torch.Tensor,
    counts: torch.Tensor,
    out: torch.Tensor,
    lengths: torch.Tensor,
    *,
    wait_fn: Callable[[], None] | None = None,
) -> torch.Tensor | None:
    """Validate consumer tensors and run fused QKV + Ring-4 source consumer."""
    from . import run_qkv_source_consumer, supports_source_consumer

    common = dict(block_table=block_table, cu_seqlens_q=query_start_loc, seqused_k=cache_seq_lens)
    index_query = hidden.new_empty((6, 2048), dtype=torch.uint8)
    index_scales = hidden.new_empty((6, 128), dtype=torch.uint8)
    index_weight_out = hidden.new_empty((6, 32), dtype=torch.float32)
    if not supports_source_consumer(
        index_query.view(6, 32, 64),
        index_scales.view(6, 32, 2, 2),
        index_weight_out,
        cache,
        common,
        positions,
        candidates,
        counts,
        out,
        lengths,
    ):
        return None
    if wait_fn is not None:
        wait_fn()
    return run_qkv_source_consumer(
        *args,
        scale_stride=stride,
        hidden=hidden,
        index_weight=index_weights[0],
        index_scale=index_weights[1],
        index_head_weight=index_weights[2],
        index_weight_partial=hidden.new_empty((96, 32), dtype=torch.float32),
        index_query=index_query,
        index_query_scales=index_scales,
        index_query_weight=index_weight_out,
        key=cache[0],
        key_scales=cache[1],
        table=block_table,
        positions=positions,
        cu=query_start_loc,
        used=cache_seq_lens,
        candidates=candidates,
        counts=counts,
        scores=hidden.new_empty((6, 32768), dtype=torch.uint16),
        out=out,
        lengths=lengths,
    )


def _validate_source_wk_and_planes(
    hidden: torch.Tensor,
    ratio: int,
    wk_weight: torch.Tensor,
    knorm_weight: torch.Tensor,
    slots: torch.Tensor,
    flat: torch.Tensor | None,
    key: torch.Tensor,
    scale: torch.Tensor,
    fold: torch.Tensor | None,
    compressed: torch.Tensor,
) -> tuple[tuple[torch.Tensor, ...], tuple[int, ...], int] | None:
    if (
        wk_weight.shape != (128, 512)
        or knorm_weight.shape != (128,)
        or any(
            w.dtype != torch.bfloat16 or w.device != hidden.device or not w.is_contiguous()
            for w in (wk_weight, knorm_weight)
        )
        or flat is None
        or flat.ndim != 1
        or flat.numel() < 6
        or slots.shape != (6, 2)
        or any(
            t.dtype not in (torch.int32, torch.int64) or t.device != hidden.device or not t.is_contiguous()
            for t in (slots, flat)
        )
    ):
        return None
    cache_rows = 128 // ratio
    planes = (
        byte_plane(key, cache_rows, 64, hidden.device),
        byte_plane(scale, cache_rows, 4, hidden.device),
        byte_plane(fold, cache_rows // 8, 544, hidden.device)
        if fold is not None
        else byte_plane(key, cache_rows, 64, hidden.device),
        byte_plane(compressed, cache_rows, 320, hidden.device),
    )
    if (
        any(p is None for p in planes)
        or key.shape[0] != scale.shape[0]
        or (fold is not None and fold.shape[0] != key.shape[0])
    ):
        return None
    cache_planes, pitches = zip(*(p for p in planes if p is not None), strict=True)
    return cache_planes, pitches, cache_rows


def run_source_cache_publish_checked(
    args: tuple[Any, ...],
    stride: int,
    hidden: torch.Tensor,
    ratio: int,
    index_weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    wk_weight: torch.Tensor,
    knorm_weight: torch.Tensor,
    knorm_eps: float,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    slots: torch.Tensor,
    flat: torch.Tensor | None,
    key: torch.Tensor,
    scale: torch.Tensor,
    fold: torch.Tensor | None,
    compressed: torch.Tensor,
    source_proj: tuple[Any, ...],
    *,
    reindex_info: tuple[Any, ...] | None = None,
    wait_compressor_fn: Callable[[], None] | None = None,
    wait_reindex_fn: Callable[[], None] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool] | None:
    """Validate source cache planes and optional C2 reindex, then run source publish."""
    if ratio not in (1, 2):
        return None
    if ratio == 2 and any(
        t is None
        or t.dtype != torch.float32
        or t.device != hidden.device
        or not t.is_contiguous()
        or t.numel() != 6 * 64
        for t in (cos, sin)
    ):
        return None
    validated = _validate_source_wk_and_planes(
        hidden, ratio, wk_weight, knorm_weight, slots, flat, key, scale, fold, compressed
    )
    if validated is None or cos is None or sin is None or flat is None:
        return None
    cache_planes, pitches, cache_rows = validated
    weight, scratch, gamma, state_args, ring_pages, compressor_eps = source_proj
    if wait_compressor_fn is not None:
        wait_compressor_fn()
    iq = hidden.new_empty((6, 2048), dtype=torch.uint8)
    iq_scale = hidden.new_empty((6, 128), dtype=torch.uint8)
    iq_weight = hidden.new_empty((6, 32), dtype=torch.float32)
    reindex_layout = None
    reindex_args: tuple[Any, ...] = ()
    from . import run_source_cache_publish, supports_source_consumer

    if ratio == 2 and reindex_info is not None:
        positions, table, cu, used, residual, candidates, out, lengths = reindex_info
        if (
            all(isinstance(t, torch.Tensor) for t in (table, cu, used, positions, residual))
            and table.shape[1] * key.shape[1] <= 16384
            and supports_source_consumer(
                iq.view(6, 32, 64),
                iq_scale.view(6, 32, 2, 2),
                iq_weight,
                (key, scale),
                dict(block_table=table, cu_seqlens_q=cu, seqused_k=used),
                positions,
                candidates,
                residual,
                out,
                lengths,
                ratio=2,
            )
        ):
            if wait_reindex_fn is not None:
                wait_reindex_fn()
            scores = hidden.new_empty((6, 32768), dtype=torch.uint16)
            reindex_layout = (key.shape[0], key.stride(0), table.shape[1], positions.dtype)
            reindex_args = (
                key.flatten(1),
                scale.flatten(1),
                table,
                positions,
                cu,
                used,
                candidates.view(6, 2048),
                residual,
                scores,
                out,
                lengths.view(-1),
            )
    run_source_cache_publish(
        *args,
        hidden,
        *index_weights,
        hidden.new_empty((96, 32), dtype=torch.float32),
        iq,
        iq_scale,
        iq_weight,
        hidden.new_empty((6, 512)),
        wk_weight.detach(),
        knorm_weight.detach(),
        cos.view(6, 64),
        sin.view(6, 64),
        hidden.new_empty((6, 128)),
        hidden.new_empty((6, 128)),
        hidden.new_empty((6, 64), dtype=torch.uint8),
        hidden.new_empty((6,), dtype=torch.int32).view(torch.uint32),
        slots,
        flat[:6],
        *cache_planes,
        *pitches,
        float(knorm_eps),
        hidden,
        weight,
        scratch,
        gamma,
        compressor_eps,
        *state_args,
        *reindex_args,
        projection_stride=stride,
        cache_page_rows=cache_rows,
        folded=fold is not None,
        ratio=ratio,
        ring_pages=ring_pages,
        index64=slots.dtype == torch.int64,
        flat64=flat.dtype == torch.int64,
        reindex_layout=reindex_layout,
    )
    return (
        args[17].view(6, 8, 512),
        iq.view(6, 32, 64),
        iq_scale.view(6, 32, 2, 2),
        iq_weight,
        reindex_layout is not None,
    )


def run_short_candidate_source_checked(
    args: tuple[Any, ...],
    stride: int,
    hidden: torch.Tensor,
    index_weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    wk_weight: torch.Tensor,
    knorm_weight: torch.Tensor,
    knorm_eps: float,
    cos: torch.Tensor,
    sin: torch.Tensor,
    slots: torch.Tensor,
    flat: torch.Tensor | None,
    positions: torch.Tensor,
    used: torch.Tensor | None,
    key: torch.Tensor,
    scale: torch.Tensor,
    fold: torch.Tensor | None,
    compressed: torch.Tensor,
    source_proj: tuple[Any, ...],
    topk_indices: torch.Tensor | None,
    topk_lengths: torch.Tensor | None,
    candidates: torch.Tensor | None,
    candidate_lengths: torch.Tensor | None,
) -> bool:
    """Co-publish C1 KV, chronological candidates, and TopK in the short graph."""
    if (
        positions.dtype != torch.int64
        or used is None
        or used.shape != (1,)
        or used.dtype != torch.int32
        or any(t.device != hidden.device or not t.is_contiguous() for t in (positions, used))
        or any(t is None for t in (topk_indices, topk_lengths, candidates, candidate_lengths))
    ):
        return False
    validated = _validate_source_wk_and_planes(
        hidden, 1, wk_weight, knorm_weight, slots, flat, key, scale, fold, compressed
    )
    if validated is None or flat is None:
        return False
    cache_planes, pitches, _ = validated
    weight, scratch, gain, _, _, eps = source_proj
    assert (
        topk_indices is not None
        and topk_lengths is not None
        and candidates is not None
        and candidate_lengths is not None
    )
    from . import run_source_cache_publish

    run_source_cache_publish(
        *args,
        hidden,
        *index_weights,
        hidden.new_empty((96, 32), dtype=torch.float32),
        hidden.new_empty((6, 2048), dtype=torch.uint8),
        hidden.new_empty((6, 128), dtype=torch.uint8),
        hidden.new_empty((6, 32), dtype=torch.float32),
        hidden.new_empty((6, 512)),
        wk_weight.detach(),
        knorm_weight.detach(),
        cos.view(6, 64),
        sin.view(6, 64),
        hidden.new_empty((6, 128)),
        hidden.new_empty((6, 128)),
        hidden.new_empty((6, 64), dtype=torch.uint8),
        hidden.new_empty((6,), dtype=torch.int32).view(torch.uint32),
        slots,
        flat[:6],
        *cache_planes,
        *pitches,
        float(knorm_eps),
        hidden,
        weight,
        scratch,
        gain,
        eps,
        positions,
        used,
        topk_indices[:6],
        topk_lengths[:6].view(6),
        candidates[:6].view(6, 2048),
        candidate_lengths[:6].view(6),
        hidden.new_empty((1024,), dtype=torch.int32),
        projection_stride=stride,
        cache_page_rows=128,
        folded=fold is not None,
        ratio=1,
        index64=slots.dtype == torch.int64,
        flat64=flat.dtype == torch.int64,
        short_l20=True,
    )
    return True


def try_publish_full_index(
    indices: torch.Tensor,
    positions: torch.Tensor,
    candidate_out: torch.Tensor,
    candidate_length: torch.Tensor,
    common: dict[str, Any],
    indices_output: torch.Tensor | None,
    topk_lengths: torch.Tensor | None,
    candidates: torch.Tensor | None,
    candidate_lengths: torch.Tensor | None,
    *,
    short: bool,
) -> bool:
    """Validate 6-row QLI outputs and run fused full-index publish."""
    if any(
        t is None or not t.is_contiguous() or t.dtype != torch.int32
        for t in (indices, candidate_out, candidate_length, indices_output, topk_lengths, candidates, candidate_lengths)
    ):
        return False
    assert (
        indices_output is not None
        and topk_lengths is not None
        and candidates is not None
        and candidate_lengths is not None
    )
    from . import publish_full_index

    publish_full_index(
        indices.squeeze(1),
        positions,
        candidate_out,
        candidate_length,
        common,
        indices_output,
        topk_lengths,
        candidates,
        candidate_lengths,
        short=short,
    )
    return True


def try_run_qsli_consumer(
    q: torch.Tensor,
    qs: torch.Tensor,
    w: torch.Tensor,
    source_cache: tuple[torch.Tensor, ...],
    common: dict[str, Any],
    positions: torch.Tensor,
    candidates: torch.Tensor,
    candidate_lengths: torch.Tensor,
    indices_output: torch.Tensor,
    topk_lengths: torch.Tensor,
) -> bool:
    """Validate and execute fused 6-row QSLI consumer."""
    from . import run_source_consumer, supports_source_consumer

    if not supports_source_consumer(
        q, qs, w, source_cache, common, positions, candidates, candidate_lengths, indices_output, topk_lengths
    ):
        return False
    run_source_consumer(
        q,
        qs,
        w,
        *source_cache[:2],
        common["block_table"],
        positions,
        common["cu_seqlens_q"],
        common["seqused_k"],
        candidates,
        candidate_lengths,
        q.new_empty((6, 32768), dtype=torch.uint16),
        indices_output,
        topk_lengths,
    )
    return True


def native_cache_supported(cache: torch.Tensor, row_bytes: int) -> bool:
    """Check strided A5 byte-plane layout before dispatching native MLA."""
    return (
        cache.dtype == torch.uint8
        and cache.ndim == 4
        and 0 < cache.shape[1] <= 1024
        and cache.shape[2:] == (1, row_bytes)
        and cache.stride()[1:] == (row_bytes, row_bytes, 1)
        and cache.stride(0) >= cache.shape[1] * row_bytes
    )


def try_run_native_qsmla(
    q: torch.Tensor,
    ori_kv: torch.Tensor,
    ori_indices: torch.Tensor,
    ori_block_table: torch.Tensor,
    ori_lengths: torch.Tensor,
    sinks: torch.Tensor,
    query_start_loc: torch.Tensor,
    native_plan: torch.Tensor,
    softmax_scale: float,
    *,
    cmp_kv: torch.Tensor | None = None,
    cmp_indices: torch.Tensor | None = None,
    cmp_block_table: torch.Tensor | None = None,
    cmp_lengths: torch.Tensor | None = None,
    wait_fn: Callable[[], None] | None = None,
) -> torch.Tensor | None:
    """Validate N8 layouts and run native mixed-quant sparse MLA."""
    has_cmp = cmp_kv is not None
    if (
        q.shape[1:] != (8, 512)
        or q.dtype != torch.bfloat16
        or not q.is_contiguous()
        or not native_cache_supported(ori_kv, 544)
        or (has_cmp and not native_cache_supported(cmp_kv, 320))
    ):
        return None
    if wait_fn is not None:
        wait_fn()
    from . import run_qsmla_n8

    output = torch.empty_like(q)
    run_qsmla_n8(
        q,
        ori_kv,
        ori_indices.reshape(q.shape[0], 1, -1).to(torch.int32).contiguous(),
        ori_block_table.contiguous(),
        ori_lengths.reshape(-1, 1).contiguous(),
        output,
        sinks.detach().float().contiguous(),
        query_start_loc.int().contiguous(),
        native_plan,
        softmax_scale,
        cmp_kv=cmp_kv,
        cmp_sparse_indices=cmp_indices,
        cmp_block_table=cmp_block_table.contiguous() if has_cmp and cmp_block_table is not None else None,
        cmp_topk_length=cmp_lengths.contiguous() if cmp_lengths is not None else None,
    )
    return output


def run_draft_swa_inputs_checked(
    positions: torch.Tensor,
    slots: torch.Tensor,
    cu: torch.Tensor,
    seq_lens: torch.Tensor,
    coords: torch.Tensor,
    flat: torch.Tensor,
    indices: torch.Tensor,
    lengths: torch.Tensor,
    rope_tables: tuple[torch.Tensor, ...],
    rope_outputs: tuple[torch.Tensor, ...],
    page_size: int,
    *,
    device_metadata_enabled: bool,
    a5_smla_metadata: torch.Tensor | None,
    native_smla_buffers: dict[tuple[int, int], torch.Tensor],
    cache_owner: Any = None,
    markov_prep: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int] | None = None,
    prepared_out: list[Any] | None = None,
) -> tuple[bool, torch.Tensor | None]:
    """Validate 5-row draft SWA metadata tensors and run fused SWA inputs (+ optional plan)."""
    int_dtypes = (torch.int32, torch.int64)
    if (
        positions.shape != (5,)
        or positions.dtype not in int_dtypes
        or slots.shape != (5,)
        or slots.dtype not in int_dtypes
        or cu.shape != (2,)
        or cu.dtype != torch.int32
        or seq_lens.shape != (1,)
        or seq_lens.dtype != torch.int32
        or indices.shape != (5, 1, 256)
        or indices.dtype != torch.int32
        or lengths.shape != (5, 1)
        or lengths.dtype != torch.int32
        or any(
            t.device != positions.device or not t.is_contiguous()
            for t in (positions, cu, seq_lens, slots, coords, flat, indices, lengths)
        )
    ):
        return False, None
    from . import build_draft_table, build_qsmla_n8_metadata, run_draft_swa_inputs5

    table = getattr(cache_owner, "_native_draft_smla_table", None) if cache_owner is not None else None
    if table is None and not torch.npu.is_current_stream_capturing():
        table = build_draft_table(positions.device, build_qsmla_n8_metadata)
        if cache_owner is not None:
            cache_owner._native_draft_smla_table = table
    if (
        table is not None
        and not device_metadata_enabled
        and a5_smla_metadata is not None
        and a5_smla_metadata.numel() == 1024
    ):
        from ..spec_decode.markov import run_swa_plan5

        plan_key = (0, 5)
        if plan_key not in native_smla_buffers:
            native_smla_buffers[plan_key] = torch.empty_like(a5_smla_metadata)
        native_plan = native_smla_buffers[plan_key]
        if markov_prep is not None:
            if len(markov_prep) == 9:
                idx_map, sample_pos, prev, temps, seeds, rank, cache_rows, meta_out, noise_out = markov_prep
            else:
                idx_map, sample_pos, prev, temps, seeds, rank, cache_rows = markov_prep
                meta_out = noise_out = None
            prepared = run_swa_plan5(
                slots,
                cu,
                positions,
                seq_lens,
                coords,
                flat,
                indices,
                lengths,
                rope_tables,
                rope_outputs,
                native_plan,
                table,
                page_size=page_size,
                idx_mapping=idx_map,
                sample_positions=sample_pos,
                previous=prev,
                temperature=temps,
                seeds=seeds,
                rank=rank,
                cache_rows=cache_rows,
                meta_out=meta_out,
                noise_out=noise_out,
            )
            if prepared_out is not None and prepared is not None:
                prepared_out.append(prepared)
        else:
            run_swa_plan5(
                slots,
                cu,
                positions,
                seq_lens,
                coords,
                flat,
                indices,
                lengths,
                rope_tables,
                rope_outputs,
                native_plan,
                table,
                page_size=page_size,
            )
        return True, native_plan
    run_draft_swa_inputs5(
        slots,
        cu,
        positions,
        seq_lens,
        coords,
        flat,
        indices,
        lengths,
        *rope_tables,
        *rope_outputs,
        page_size=page_size,
    )
    return True, None


def run_native_smla_plan_checked(
    native_plan: torch.Tensor,
    plan_ratio: int,
    metadata_tokens: int,
    noncausal: bool,
    window_size: int,
    index_topk: int,
    num_reqs: int,
    num_prefills: int,
    positions: torch.Tensor | None,
    ori_topk_length: torch.Tensor | None,
    seq_lens: torch.Tensor,
    query_start_loc: torch.Tensor,
    req_query_start_loc: torch.Tensor,
    lengths_buf: torch.Tensor,
    *,
    five_batch: dict[str, Any] | None = None,
    owned_plans: dict[int, torch.Tensor] | None = None,
    submission: Any = None,
    cache_owner: Any = None,
) -> None:
    """Populate a native N8 MLA plan via draft table, fused 5-plan, decode plan, or whole-row fallback."""
    from . import (
        build_draft_table,
        build_five_decode_plans,
        build_qsmla_n8_metadata,
        copy_draft_plan,
        run_decode_plan,
    )
    from .qsmla_n8 import _get_cube_core_num

    if plan_ratio == 0 and metadata_tokens == 5 and noncausal and window_size == 128:
        table = getattr(cache_owner, "_native_draft_smla_table", None) if cache_owner is not None else None
        if table is None and not torch.npu.is_current_stream_capturing():
            table = build_draft_table(native_plan.device, build_qsmla_n8_metadata)
            if cache_owner is not None:
                cache_owner._native_draft_smla_table = table
        if table is not None:
            copy_draft_plan(native_plan, table, req_query_start_loc)
            return
    if (
        not noncausal
        and metadata_tokens == 6
        and num_reqs == 1
        and num_prefills == 0
        and window_size == 128
        and index_topk == 512
        and positions is not None
        and positions.numel() >= 6
        and positions.is_contiguous()
        and ori_topk_length is not None
        and ori_topk_length.numel() >= 6
        and ori_topk_length.is_contiguous()
        and query_start_loc.is_contiguous()
        and native_plan.numel() == 1024
        and _get_cube_core_num(native_plan.device) >= 28
    ):
        if five_batch is not None and owned_plans is not None and len(owned_plans) == 3:
            pair = five_batch.get("qli:decode_table_inputs")
            if submission is not None and pair is not None and len(pair) == 2:
                if five_batch.get("decode_five:submitted") is submission:
                    return
                if five_batch.get("qli:decode_table_submission") is not submission:
                    build_five_decode_plans(owned_plans, positions, ori_topk_length, seq_lens, query_start_loc, pair)
                    five_batch["decode_five:submitted"] = submission
                    five_batch["qli:decode_table_submission"] = submission
                    return
        run_decode_plan(native_plan, positions, ori_topk_length, seq_lens, query_start_loc, plan_ratio)
        return
    native_plan.copy_(
        build_qsmla_n8_metadata(
            lengths_buf, lengths_buf, cu_seqlens_q=req_query_start_loc, has_cmp_kv=bool(plan_ratio), split_kv=False
        )
    )


def get_or_build_qli_table(
    device: torch.device,
    compress_ratio: int,
    builder_fn: Callable[..., torch.Tensor],
    *,
    cache_owner: Any = None,
) -> torch.Tensor | None:
    """Return or lazily build the QLI decode plan lookup table outside graph capture."""
    table = getattr(cache_owner, "_decode_qli_table", None) if cache_owner is not None else None
    if table is None and not torch.npu.is_current_stream_capturing():
        from . import build_qli_table

        table = build_qli_table(device, compress_ratio, builder_fn)
        if cache_owner is not None:
            cache_owner._decode_qli_table = table
    return table


def try_copy_qli_plan(
    out: torch.Tensor,
    compress_ratio: int,
    builder_fn: Callable[..., torch.Tensor],
    query_start_loc: torch.Tensor,
    cache_seq_lens: torch.Tensor,
    residual: torch.Tensor | None,
    *,
    cache_owner: Any = None,
) -> bool:
    """Populate a QLI decode metadata buffer from its cached lookup table."""
    table = get_or_build_qli_table(out.device, compress_ratio, builder_fn, cache_owner=cache_owner)
    if table is None:
        return False
    from . import copy_qli_plan

    copy_qli_plan(out, table, query_start_loc, cache_seq_lens, residual)
    return True


def can_use_qli_decode_table(
    qli_metadata: torch.Tensor,
    cache_seq_lens: torch.Tensor | None,
    query_start_loc: torch.Tensor,
    compress_ratio: int,
    candidate_blocks: int,
    candidate_block_size: int,
    residual: torch.Tensor | None,
) -> bool:
    """Validate QLI decode plan table tensor shapes and dtypes."""
    return (
        qli_metadata.shape == (1024,)
        and cache_seq_lens is not None
        and cache_seq_lens.shape == (1,)
        and cache_seq_lens.dtype == torch.int32
        and cache_seq_lens.is_contiguous()
        and query_start_loc.shape == (2,)
        and query_start_loc.dtype == torch.int32
        and query_start_loc.is_contiguous()
        and (
            (compress_ratio == 1 and candidate_blocks == 2048 and candidate_block_size == 8)
            or (
                compress_ratio == 2
                and candidate_blocks == -1
                and residual is not None
                and residual.dtype == torch.int32
                and residual.is_contiguous()
            )
        )
    )


def validate_c1_source_projection(
    hidden: torch.Tensor, weight: torch.Tensor, norm_weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[()], int, float] | None:
    """Validate C1 source compressor weight/norm tensors and allocate scratch."""
    if (
        norm_weight.shape != (512,)
        or norm_weight.dtype != torch.bfloat16
        or norm_weight.device != hidden.device
        or not norm_weight.is_contiguous()
        or weight.shape != (512, 5120)
        or weight.dtype != torch.bfloat16
        or weight.device != hidden.device
        or not weight.is_contiguous()
    ):
        return None
    return weight.detach(), hidden.new_empty((6, 512)), norm_weight.detach(), (), 0, float(eps)


def bind_c2_decode_tensors(
    hidden: torch.Tensor,
    max_query_len: int,
    meta: torch.Tensor | None,
    ring: torch.Tensor,
    gamma: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float] | None:
    """Validate six-row C2 decode compressor tensors and return kernel operands."""
    if (
        weight is None
        or hidden.shape != (6, 5120)
        or hidden.dtype != torch.bfloat16
        or not hidden.is_contiguous()
        or hidden.device.type != "npu"
        or max_query_len < 6
        or meta is None
        or meta.shape != (5, 1)
        or meta.dtype != torch.int32
        or ring.ndim != 3
        or ring.shape[1:] != (32, 1024)
        or ring.shape[0] == 0
        or ring.dtype != torch.float32
        or gamma.shape != (512,)
        or gamma.dtype != torch.bfloat16
        or any(t.device != hidden.device or not t.is_contiguous() for t in (meta, ring, gamma))
    ):
        return None
    return weight, gamma.detach(), meta.view(5), ring.view(-1, 1024), float(eps)


def try_compress_c2_decode(
    hidden: torch.Tensor, weight: torch.Tensor, gamma: torch.Tensor, meta: torch.Tensor, ring: torch.Tensor, eps: float
) -> torch.Tensor:
    """Allocate C2 decode scratch and invoke run_c2_compress."""
    from .c2_compress import run_c2_compress

    projected = hidden.new_empty((6, 1024), dtype=torch.float32)
    out = hidden.new_empty((6, 512))
    run_c2_compress(hidden, weight, projected, gamma, meta, ring, out, eps)
    return out


def validate_opt41_replay_key_tensors(
    prefill: torch.Tensor | None,
    cpu_query: torch.Tensor,
    pos: torch.Tensor | None,
    query: torch.Tensor,
    seq: torch.Tensor,
) -> bool:
    """Validate host and device tensors for 6-row OPT-41 metadata replay."""
    return not (
        prefill is None
        or prefill.device.type != "cpu"
        or prefill.numel() != 1
        or bool(prefill[0])
        or cpu_query.device.type != "cpu"
        or cpu_query.shape != (2,)
        or int(cpu_query[0]) != 0
        or int(cpu_query[1]) != 6
        or pos is None
        or pos.device.type != "npu"
        or pos.dtype != torch.int64
        or pos.shape != (6,)
        or query.shape != (2,)
        or query.dtype != torch.int32
        or seq.shape != (1,)
        or seq.dtype != torch.int32
        or any(t.device != pos.device or not t.is_contiguous() for t in (pos, query, seq))
        or torch.npu.is_current_stream_capturing()
    )


def build_opt41_replay_plan(
    seq: torch.Tensor,
    dst: torch.Tensor,
    lengths: tuple[torch.Tensor, torch.Tensor] | None,
    window: tuple[int, torch.Tensor, torch.Tensor] | None,
    ring_candidates: list[tuple[torch.Tensor, ...]],
    rope_tables: list[torch.Tensor] | None,
    rope_outputs: list[torch.Tensor] | None,
    jobs: list[tuple[Any, Any]],
    positions: torch.Tensor,
    query: torch.Tensor,
) -> tuple[tuple[Any, ...], dict[str, Any]] | None:
    """Validate OPT-41 replay buffers and pack arguments/options for run_opt41_attn_meta."""
    if any(t.shape != (1,) or t.dtype != torch.int32 or t.device != seq.device for t in (dst, *(lengths or ()))):
        return None
    if window is not None:
        size, indices, counts = window
        if (
            indices.numel() != 6 * size
            or counts.numel() != 6
            or any(t.dtype != torch.int32 or t.device != seq.device or not t.is_contiguous() for t in (indices, counts))
        ):
            return None
    ring = None
    for candidate in ring_candidates:
        block_table, meta_block_table, src0, src1, ctrl, mask, src_pos, cos, sin = candidate
        if (
            meta_block_table.data_ptr() != block_table.data_ptr()
            or ctrl.shape != (5, 1)
            or mask.shape != (6,)
            or src_pos.shape != (6,)
            or src0.shape[-1] != 64
            or src0.stride() != src1.stride()
            or cos.shape != (6, 1, 1, 64)
            or sin.shape != (6, 1, 1, 64)
            or cos.stride() != sin.stride()
        ):
            return None
        current = (block_table, src0, src1, ctrl, mask, src_pos, cos, sin)
        if ring is not None and any(a.data_ptr() != b.data_ptr() for a, b in zip(ring, current, strict=True)):
            return None
        ring = current
    rope = None
    if rope_tables is not None and rope_outputs is not None:
        if len(rope_tables) != 4 or len(rope_outputs) != 4:
            return None
        length = rope_tables[0].shape[0]
        if (
            not 0 < length <= 1048576
            or any(t.shape != (length, 1, 1, 64) for t in rope_tables)
            or any(t.shape != (6, 1, 1, 64) for t in rope_outputs)
            or any(
                t.device != seq.device or t.dtype != torch.float32 or not t.is_contiguous()
                for t in rope_tables + rope_outputs
            )
        ):
            return None
        rope = (*rope_tables, *rope_outputs)
    rows = []
    first_dtype = jobs[0][1].slots.dtype
    for _, job in jobs:
        if (
            job.batch_key() is None
            or job.num_tokens != 6
            or job.num_actual_reqs != 1
            or job.num_actual_tokens != 6
            or job.compress_ratio not in (1, 2)
            or job.page_size not in (64, 128)
            or not 0 < job.slots.stride(0) <= (1 << 24)
            or job.slots.dtype != first_dtype
            or job.slots.shape != (6,)
            or job.coordinates.shape != (6, 2)
            or job.flat_slots.shape != (6,)
            or job.positions.data_ptr() != positions.data_ptr()
            or job.query_start_loc.data_ptr() != query.data_ptr()
            or job.positions.stride(0) != 1
            or job.query_start_loc.stride(0) != 1
            or any(t.device != positions.device for t in (job.slots, job.coordinates, job.flat_slots))
        ):
            return None
        control = (
            (job.slots.stride(0) << 3)
            | (int(job.skip_update) << 2)
            | (int(job.compress_ratio == 2) << 1)
            | int(job.page_size == 64)
        )
        rows.append((job.slots.data_ptr(), job.coordinates.data_ptr(), job.flat_slots.data_ptr(), control))
    desc = torch.tensor(rows, dtype=torch.int64, device=positions.device)
    size, indices, counts = window or (1, dst, dst)
    ring_args = ring or (dst,) * 8
    _, full_cos, _, ctrl, mask, src_pos, cos, _ = ring_args
    args = (
        seq,
        dst,
        *(lengths or (dst, dst)),
        query,
        positions,
        *ring_args,
        *(rope or (dst,) * 8),
        indices,
        counts,
        desc,
        None,
        None,
        None,
        None,
        0,
        None,
        None,
        0,
        1,
        1,
        False,
        query.stride(0),
        positions.stride(0),
        full_cos.stride(0),
        full_cos.stride(-1),
        ctrl.stride(0),
        mask.stride(0),
        src_pos.stride(0),
        cos.stride(0),
        cos.stride(-1),
    )
    options = dict(
        num_tokens=6,
        num_history_requests=0,
        num_packed_rows=len(jobs),
        HAS_C2_LENS=lengths is not None,
        HAS_C2_RING=ring is not None,
        HAS_ROPE=rope is not None,
        ROPE_N=rope[0].shape[0] if rope is not None else 1,
        HAS_SWA_WIN=window is not None,
        WINDOW_SIZE=size,
        WIN_BLOCK=1 << (size - 1).bit_length(),
        SLOTS_ARE_INT32=first_dtype == torch.int32,
    )
    return args, options
