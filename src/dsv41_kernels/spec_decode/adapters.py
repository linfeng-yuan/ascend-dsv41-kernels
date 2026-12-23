# SPDX-License-Identifier: Apache-2.0
"""High-level pure-tensor adapters for TP8 speculative decoding and sampling."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch


def _is_internal_npu_format(tensor: torch.Tensor) -> bool:
    if tensor.device.type != "npu":
        return False
    import torch_npu

    return int(torch_npu.get_npu_format(tensor)) not in (0, 2)


def weight_identity(weight: torch.Tensor) -> tuple[Any, ...]:
    """Never read the version counter of an inference tensor."""
    return id(weight), weight.data_ptr(), None if weight.is_inference() else weight._version


def try_tp8_lmhead_projection(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    *,
    gather: bool = False,
    greedy: bool = False,
    ubmem_ctx: Any = None,
    cache_owner: Any = None,
) -> tuple[torch.Tensor, Any] | None:
    """Validate LM-head tensors, lazily pack weight, and run TP8 LM-head projection."""
    if (
        hidden_states.shape not in ((5, 5120), (6, 5120))
        or hidden_states.device.type != "npu"
        or hidden_states.dtype != torch.bfloat16
        or not hidden_states.is_contiguous()
        or (greedy and (gather or hidden_states.shape[0] != 6))
        or weight.shape != (16160, 5120)
        or weight.dtype != torch.bfloat16
        or weight.device != hidden_states.device
        or not weight.is_contiguous()
        or _is_internal_npu_format(weight)
        or _is_internal_npu_format(hidden_states)
    ):
        return None
    rows = hidden_states.shape[0]
    from . import pack_lmhead, run_tp8_lmhead

    identity = weight_identity(weight)
    cached = getattr(cache_owner, "_dsv41_lmhead", None) if cache_owner is not None else None
    capturing = torch.npu.is_current_stream_capturing()
    if cached is None or cached[0] != identity:
        if capturing:
            return None
        specializations: set[tuple[Any, ...]] = set()
        cached = (identity, pack_lmhead(weight.detach()), specializations)
        if cache_owner is not None:
            cache_owner._dsv41_lmhead = cached
    from .._internal.core_grid import stream_grid

    key = (rows, gather, greedy, stream_grid(torch.npu.current_stream()))
    if capturing and key not in cached[2]:
        return None
    result = run_tp8_lmhead(hidden_states, cached[1], ubmem_ctx=ubmem_ctx if gather else None, greedy=greedy)
    cached[2].add(key)
    return result


def try_tp8_mix_lmhead_projection(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    pre: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    weight: torch.Tensor,
    *,
    aux_inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    aux_outputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | list[torch.Tensor] | None = None,
    greedy: bool = False,
    cache_owner: Any = None,
) -> tuple[torch.Tensor, torch.Tensor | None, list[torch.Tensor] | None] | None:
    """Validate MIX LM-head inputs, reuse cached packed LM-head weights, and launch fused MIX kernel."""
    from .._internal.core_grid import stream_grid
    from . import compile_mix_lmhead, pack_lmhead, run_tp8_mix_lmhead

    if x.device.type != "npu" or x.ndim != 2:
        return None
    grid = stream_grid(torch.npu.current_stream())

    identity = weight_identity(weight)
    cached = getattr(cache_owner, "_dsv41_lmhead", None) if cache_owner is not None else None
    capturing = torch.npu.is_current_stream_capturing()
    if cached is not None and cached[0] == identity and not capturing:
        fast_cache = getattr(cache_owner, "_dsv41_mix_fast", None)
        if fast_cache is not None:
            aux_ptrs = (
                tuple(t.data_ptr() for t in aux_inputs) if aux_inputs is not None else (),
                tuple(t.data_ptr() for t in aux_outputs) if aux_outputs is not None else (),
            )
            fkey = (
                grid,
                float(norm_eps),
                x.shape[0],
                x.data_ptr(),
                residual.data_ptr(),
                post.data_ptr(),
                comb.data_ptr(),
                pre.data_ptr(),
                norm_weight.data_ptr(),
                aux_ptrs,
                greedy,
            )
            entry = fast_cache.get(fkey)
            if entry is not None:
                fn, call_args, out_t, pairs_t, aux_outs = entry
                fn(*call_args)
                return out_t, pairs_t, aux_outs

    rows = x.shape[0] if x.ndim == 2 else 0
    if (
        rows not in (5, 6)
        or (greedy and rows != 6)
        or x.shape != (rows, 5120)
        or residual.shape != (rows, 4, 5120)
        or post.shape != (rows, 4)
        or comb.shape != (rows, 4, 4)
        or pre.shape != (rows, 4)
        or norm_weight.shape != (5120,)
        or weight.shape != (16160, 5120)
        or x.device.type != "npu"
        or any(
            t.device != x.device or not t.is_contiguous() or _is_internal_npu_format(t)
            for t in (x, residual, post, comb, pre, norm_weight, weight, *(aux_inputs or ()))
        )
        or any(t.dtype != torch.bfloat16 for t in (x, residual, norm_weight, weight, *(aux_inputs or ())))
        or any(t.dtype != torch.float32 for t in (post, comb, pre))
    ):
        return None
    if aux_inputs is not None and (len(aux_inputs) != 3 or any(t.shape != (rows, 4, 5120) for t in aux_inputs)):
        return None

    if cached is None or cached[0] != identity:
        if capturing:
            return None
        specializations: set[Any] = set()
        cached = (identity, pack_lmhead(weight.detach()), specializations)
        if cache_owner is not None:
            cache_owner._dsv41_lmhead = cached
            cache_owner._dsv41_mix_fast = {}
    key = ("mix", rows, aux_inputs is not None, greedy, grid)
    if capturing and key not in cached[2]:
        return None
    if not capturing and cache_owner is not None and (aux_inputs is None or aux_outputs is not None):
        if aux_outputs is not None and (
            len(aux_outputs) != 3
            or any(
                t.device != x.device or t.shape != (rows, 5120) or t.dtype != torch.bfloat16 or not t.is_contiguous()
                for t in aux_outputs
            )
        ):
            return None
        norm_gm = x.new_empty((rows, 5120))
        rms_scr = x.new_empty((rows * 16 * 8,), dtype=torch.float32)
        out_t = x.new_empty((rows, 16160))
        pairs_t = x.new_empty((1, 96), dtype=torch.float32) if greedy else None
        call_args: list[Any] = [
            x,
            residual,
            post,
            comb,
            pre,
            norm_weight.detach(),
            float(norm_eps),
            cached[1],
            norm_gm,
            rms_scr,
            out_t,
        ]
        if pairs_t is not None:
            call_args.append(pairs_t.view(-1))
        aux_outs = list(aux_outputs) if aux_outputs is not None else None
        if aux_inputs is not None and aux_outs is not None:
            call_args.extend(aux_inputs)
            call_args.extend(aux_outs)
        fn = compile_mix_lmhead(rows, has_aux=aux_inputs is not None, greedy=greedy)
        fn(*call_args)
        cached[2].add(key)
        fast_cache = getattr(cache_owner, "_dsv41_mix_fast", None)
        if fast_cache is None:
            fast_cache = {}
            cache_owner._dsv41_mix_fast = fast_cache
        aux_ptrs = (
            tuple(t.data_ptr() for t in aux_inputs) if aux_inputs is not None else (),
            tuple(t.data_ptr() for t in aux_outputs) if aux_outputs is not None else (),
        )
        fkey = (
            grid,
            float(norm_eps),
            rows,
            x.data_ptr(),
            residual.data_ptr(),
            post.data_ptr(),
            comb.data_ptr(),
            pre.data_ptr(),
            norm_weight.data_ptr(),
            aux_ptrs,
            greedy,
        )
        if len(fast_cache) < 16:
            fast_cache[fkey] = (fn, tuple(call_args), out_t, pairs_t, aux_outs)
        return out_t, pairs_t, aux_outs

    result = run_tp8_mix_lmhead(
        x,
        residual,
        post,
        comb,
        pre,
        norm_weight.detach(),
        float(norm_eps),
        cached[1],
        aux_inputs=aux_inputs,
        aux_outputs=aux_outputs,
        greedy=greedy,
    )
    cached[2].add(key)
    return result


def validate_mx_linear_tensors(
    weight: torch.Tensor, scales: torch.Tensor, ref: torch.Tensor, *, width: int, rows: int
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Validate unformatted MXFP8 weight/scale layout and return transposed views."""
    if (
        weight.shape != (width, rows)
        or scales.shape != (width // 64, rows, 2)
        or weight.dtype != torch.float8_e4m3fn
        or scales.dtype != torch.uint8
        or weight.device != ref.device
        or scales.device != ref.device
        or not weight.T.is_contiguous()
        or not scales.transpose(0, 1).is_contiguous()
        or _is_internal_npu_format(weight)
        or _is_internal_npu_format(scales)
    ):
        return None
    return weight.T, scales.transpose(0, 1).view(rows, width // 32)


def try_project_draft_context(
    aux: torch.Tensor,
    dest: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    ctx_weight: torch.Tensor,
    ctx_scales: torch.Tensor,
    *,
    fc_tensors: tuple[torch.Tensor, torch.Tensor] | None = None,
    fc_ctx: Any = None,
    fc_owner: Any = None,
    fallback_proj: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor | None:
    """Validate draft context projection tensors, pack FC if eligible, and launch fused kernel."""
    if (
        norm_eps != 1e-20
        or aux.shape != (6, 15360)
        or dest.shape != (6, 5120)
        or norm_weight.shape != (5120,)
        or any(
            t.device != dest.device or t.dtype != torch.bfloat16 or not t.is_contiguous() or _is_internal_npu_format(t)
            for t in (aux, dest, norm_weight)
        )
    ):
        return None
    layout = validate_mx_linear_tensors(ctx_weight, ctx_scales, dest, width=5120, rows=1536)
    if layout is None:
        return None
    fc: dict[str, Any] = {}
    from . import pack_draft_fc, run_draft_context_fused

    if fc_tensors is not None and fc_ctx is not None:
        fc_layout = validate_mx_linear_tensors(fc_tensors[0], fc_tensors[1], aux, width=15360, rows=640)
        if fc_layout is not None:
            key = weight_identity(fc_tensors[0])
            packed = getattr(fc_owner, "_dsv41_packed_fc", None) if fc_owner is not None else None
            if packed is None or packed[0] != key:
                if not torch.npu.is_current_stream_capturing():
                    packed = (key, pack_draft_fc(fc_layout[0]))
                    if fc_owner is not None:
                        fc_owner._dsv41_packed_fc = packed
                else:
                    packed = None
            if packed is not None:
                fc = dict(fc_packed=packed[1], fc_scales=fc_layout[1], ubmem_ctx=fc_ctx)
    if fc:
        x = aux
    else:
        if fallback_proj is None:
            return None
        x = fallback_proj(aux)
        if (
            x.shape != dest.shape
            or x.dtype != dest.dtype
            or x.device != dest.device
            or not x.is_contiguous()
            or _is_internal_npu_format(x)
        ):
            return None
    kv = dest.new_empty((6, 1536))
    run_draft_context_fused(x, norm_weight.detach(), *layout, dest, kv, eps=norm_eps, **fc)
    return kv.view(6, 3, 512)


def try_store_draft_context_kv(
    kv: torch.Tensor,
    positions: torch.Tensor,
    slots: tuple[torch.Tensor, ...],
    kv_norm_weights: tuple[torch.Tensor, ...],
    caches: tuple[torch.Tensor, ...],
    full_cos: torch.Tensor,
    full_sin: torch.Tensor,
    *,
    vector_cores: int,
) -> bool:
    """Validate all 3 draft SWA caches and RoPE tables, then publish all 3 heads together."""

    def matches(tensor: torch.Tensor, shape: tuple[int, ...], dtype: torch.dtype) -> bool:
        return tensor.shape == shape and tensor.dtype == dtype and tensor.device == kv.device and tensor.is_contiguous()

    if (
        vector_cores != 64
        or not matches(positions, (6,), torch.int64)
        or slots[0].dtype not in (torch.int32, torch.int64)
        or any(not matches(s, (6,), slots[0].dtype) for s in slots)
        or any(not matches(w, (512,), torch.bfloat16) for w in kv_norm_weights)
    ):
        return False
    from ..attention import run_ctx3_kv_write, swa_cache_view_and_gap

    for cache in caches:
        if (
            not isinstance(cache, torch.Tensor)
            or cache.device != kv.device
            or cache.ndim != 4
            or not 0 < cache.shape[0] <= 1 << 19
        ):
            return False
        view = swa_cache_view_and_gap(cache)
        if view is None or view[0].shape[0] > 1 << 33:
            return False
    n = full_cos.shape[0]
    if not 0 < n <= 1 << 24 or any(not matches(t, (n, 1, 1, 64), torch.float32) for t in (full_cos, full_sin)):
        return False
    run_ctx3_kv_write(
        kv,
        positions,
        full_cos.view(n, 64),
        full_sin.view(n, 64),
        tuple(w.detach() for w in kv_norm_weights),
        slots,
        caches,
        1e-20,
    )
    return True


def prepare_markov_weights_cached(
    w1: torch.Tensor, w2: torch.Tensor, rank: int, device: torch.device, *, cache_owner: Any = None
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Validate and lazily pack Markov w2 for this TP rank."""
    if _is_internal_npu_format(w1) or any(
        w.shape != (129280, 256) or w.dtype != torch.bfloat16 or w.device != device or not w.is_contiguous()
        for w in (w1, w2)
    ):
        return None
    key = (weight_identity(w2), rank)
    packed = getattr(cache_owner, "_dsv41_markov", None) if cache_owner is not None else None
    if packed is None or packed[0] != key:
        if torch.npu.is_current_stream_capturing():
            return None
        import torch_npu

        from . import pack_markov_weight

        weight = torch_npu.npu_format_cast(w2, 2) if _is_internal_npu_format(w2) else w2
        packed = (key, pack_markov_weight(weight, rank))
        if cache_owner is not None:
            cache_owner._dsv41_markov = packed
    return w1.detach(), packed[1]


def try_run_rejection_prefix(
    target_logits: torch.Tensor,
    target_local_argmax: torch.Tensor,
    target_local_max: torch.Tensor,
    target_local_sumexp: torch.Tensor,
    draft_sampled: torch.Tensor,
    cu_num_logits: torch.Tensor,
    pos: torch.Tensor,
    idx_mapping: torch.Tensor,
    temperature: torch.Tensor,
    seed: torch.Tensor,
    *,
    num_reqs: int,
    steps: int,
    has_draft_logits: bool,
    draft_logits: torch.Tensor | None,
    draft_max: torch.Tensor | None,
    draft_sumexp: torch.Tensor | None,
    draft_temperature: torch.Tensor,
    synthetic_rates: torch.Tensor | None,
    cumulative_log_p: torch.Tensor | None,
    residual_mass: torch.Tensor | None,
    entropy_partials: torch.Tensor | None,
    use_entropy_verify: bool,
    posterior_threshold: float,
    posterior_alpha: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Validate dense rejection-sampler tensors and run wheel prefix kernel."""
    if (
        target_logits.device.type != "npu"
        or not target_logits.is_contiguous()
        or not all(
            t.is_contiguous()
            for t in (draft_sampled, cu_num_logits, pos, idx_mapping, temperature, seed, draft_temperature)
        )
        or temperature.dtype != torch.float32
        or draft_temperature.dtype != torch.float32
        or seed.shape != temperature.shape
        or (synthetic_rates is not None and (not synthetic_rates.is_contiguous() or synthetic_rates.shape != (steps,)))
        or num_reqs <= 0
        or steps <= 0
        or (
            has_draft_logits
            and (
                draft_logits is None
                or draft_logits.shape != (temperature.numel(), steps, target_logits.shape[1])
                or draft_logits.stride(-1) != 1
            )
        )
    ):
        return None
    from . import run_rejection_prefix

    return run_rejection_prefix(
        target_logits,
        target_local_argmax,
        target_local_max,
        target_local_sumexp,
        draft_sampled,
        cu_num_logits,
        pos,
        idx_mapping,
        temperature,
        seed,
        steps=steps,
        draft_logits=draft_logits if has_draft_logits else None,
        draft_max=draft_max if has_draft_logits else None,
        draft_sumexp=draft_sumexp if has_draft_logits else None,
        draft_temperature=draft_temperature,
        synthetic_rates=synthetic_rates,
        cumulative_log_p=cumulative_log_p,
        residual_mass=residual_mass,
        entropy_partials=entropy_partials,
        posterior_threshold=posterior_threshold if use_entropy_verify else None,
        posterior_alpha=posterior_alpha,
    )


def validate_decode_graph_outputs(
    output: Any, hidden_states: torch.Tensor | None, aux_hidden_states: Any
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]] | None:
    """Validate 6-row target hidden + 3 aux outputs for alias-free graph ownership."""
    if (
        not isinstance(output, tuple)
        or len(output) != 2
        or not isinstance(output[1], list)
        or len(output[1]) != 3
        or hidden_states is None
        or len(aux_hidden_states) != 3
    ):
        return None
    current = (output[0], *output[1])
    buffers = (hidden_states, *aux_hidden_states)
    if not all(
        isinstance(x, torch.Tensor)
        and x.ndim == 2
        and x.shape[0] >= 6
        and x.shape[1] == 5120
        and x.dtype == torch.bfloat16
        and x.device.type == "npu"
        and x.device == hidden_states.device
        and x.is_contiguous()
        for x in current + buffers
    ):
        return None
    if any(x.shape[0] != 6 or x._base is not None or x.storage_offset() for x in current):
        return None
    if len({x.untyped_storage().data_ptr() for x in current + buffers}) != 8:
        return None
    return current, buffers
