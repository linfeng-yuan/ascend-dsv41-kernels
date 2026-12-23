# SPDX-License-Identifier: Apache-2.0
"""Pure tensor packing and standalone MXFP4 TP8 expert dispatch."""

from collections.abc import Hashable
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .._internal.checks import check_device, check_tensor
from .._internal.core_grid import stream_grid
from .._internal.scratch import ScratchPool
from ..comm import UbMemWindowContext, wait_for_ubmem_producer
from ..fused_layer.spec import BackEndKind, FrontEndKind, FusedLayerSpec, MHCInputs, MHCOutputs
from .config import FP4MoEConfig
from .fp4_moe import (
    DEDUP_META_I32,
    DN_BIG,
    DSPARK_EXPERTS,
    DSPARK_TOKENS,
    KP,
    LIVE_K,
    N_UP,
    TARGET_EXPERTS,
    TARGET_TOKENS,
    UP_CHUNK,
    UP_TILE,
    H,
)

_DEFAULT_CONFIG = FP4MoEConfig()


def _pack_routed_fp4(weight: torch.Tensor, scales: torch.Tensor, *, is_down: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack raw checkpoint MXFP4 weights/scales into Ascend 950DT FRACTAL_NZ FP4x2 layout."""
    w = weight.detach().view(torch.uint8)
    s = scales.detach().view(torch.uint8)
    experts = w.shape[0]
    if not is_down:
        if w.shape[1] == 2 * KP:
            g_w, u_w = w.split(KP, dim=-2)
            w = torch.cat((g_w[..., :LIVE_K, :], u_w[..., :LIVE_K, :]), dim=-2)
            g_s, u_s = s.split(KP, dim=-2)
            s = torch.cat((g_s[..., :LIVE_K, :], u_s[..., :LIVE_K, :]), dim=-2)
        if w.shape != (experts, N_UP, H // 2) or s.shape != (experts, N_UP, H // 32):
            raise ValueError(f"Invalid FP4 UP shapes: {w.shape}, {s.shape}")
        w_nz = (
            w.reshape(experts, N_UP // UP_TILE, UP_TILE, H // UP_CHUNK, UP_CHUNK // 64, 32)
            .permute(0, 1, 3, 4, 2, 5)
            .contiguous()
            .view(-1)
        )
        s_nz = s.reshape(experts, N_UP // UP_TILE, UP_TILE, H // 64, 2).transpose(2, 3).contiguous().view(-1)
        return w_nz, s_nz
    if w.shape == (experts, H, KP // 2) and s.shape == (experts, H, KP // 32):
        w_live = w[:, :, : LIVE_K // 2].contiguous()
        s_pad = s.clone()
        s_pad[:, :, LIVE_K // 32 :].fill_(127)
    elif w.shape == (experts, H, LIVE_K // 2) and s.shape == (experts, H, LIVE_K // 32):
        w_live = w.contiguous()
        s_pad = torch.full((experts, H, KP // 32), 127, dtype=torch.uint8, device=s.device)
        s_pad[:, :, : LIVE_K // 32].copy_(s)
    else:
        raise ValueError(f"Invalid FP4 DOWN shapes: {w.shape}, {s.shape}")
    w_pad = torch.zeros((experts, H, KP // 2), dtype=torch.uint8, device=w_live.device)
    w_pad[:, :, : LIVE_K // 2].copy_(w_live)
    w_nz = w_pad.reshape(experts, H // DN_BIG, DN_BIG, KP // 64, 32).permute(0, 1, 3, 2, 4).contiguous().view(-1)
    s_nz = s_pad.reshape(experts, H // DN_BIG, DN_BIG, KP // 64, 2).transpose(2, 3).contiguous().view(-1)
    return w_nz, s_nz


def pack_w13_fp4(weight: torch.Tensor, scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack routed gate/up checkpoint nibbles to the Cube's flat NZ planes."""
    return _pack_routed_fp4(weight, scale, is_down=False)


def pack_w2_fp4(weight: torch.Tensor, scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack routed down nibbles and neutral scale padding to NZ."""
    return _pack_routed_fp4(weight, scale, is_down=True)


@dataclass(frozen=True, slots=True)
class FP4MoEWeights:
    """Packed routed FP4 and shared MXFP8 expert matrices and gate inputs."""

    w13: torch.Tensor
    s13: torch.Tensor
    w2: torch.Tensor
    s2: torch.Tensor
    shared_up: torch.Tensor | None = None
    shared_up_scale: torch.Tensor | None = None
    shared_down: torch.Tensor | None = None
    shared_down_scale: torch.Tensor | None = None
    gate: torch.Tensor | None = None
    text_bias: torch.Tensor | None = None
    visual_bias: torch.Tensor | None = None
    image_mask: torch.Tensor | None = None
    multiplier: float = 1.0


class TP8FP4MoERunner:
    """Standalone TP8 MXFP4 runner with explicit graph-specific scratch ownership."""

    def __init__(self, *, draft: bool = False, config: FP4MoEConfig = _DEFAULT_CONFIG) -> None:
        self.draft = draft
        self.config = config
        self.scratch = ScratchPool()

    def run_local(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        weights: FP4MoEWeights,
        *,
        routed_scaling_factor: float = 1.0,
        capture: Hashable | None = None,
    ) -> torch.Tensor:
        """Compute this rank's routed partial for any positive row count.

        IDs must be distinct within each row and within this geometry's expert
        range. The caller supplies router probabilities and applies any
        remaining routed scale through this method's multiplier. Only the
        routed planes in `weights` are used. Pass a graph token during capture.
        """
        from torch_npu import npu

        from .local_fp4 import compile_local_fp4, pad_local_ids

        rows, experts, topk = (DSPARK_TOKENS, DSPARK_EXPERTS, 3) if self.draft else (TARGET_TOKENS, TARGET_EXPERTS, 6)
        tokens = hidden_states.shape[0] if hidden_states.ndim == 2 else 0
        if tokens < 1:
            raise ValueError("Local FP4 experts require at least one hidden-state row")
        check_tensor(hidden_states, (tokens, H), torch.bfloat16)
        check_tensor(topk_ids, (tokens, topk), contiguous=False)
        check_tensor(topk_weights, (tokens, topk), contiguous=False)
        if topk_ids.dtype not in (torch.int32, torch.int64) or not topk_weights.is_floating_point():
            raise TypeError("Expected integer expert IDs and floating-point router probabilities")
        w13, s13, w2, s2 = weights.w13, weights.s13, weights.w2, weights.s2
        planes = (w13, s13, w2, s2)
        check_device(hidden_states, topk_ids, topk_weights, *planes)
        for plane, size in zip(
            planes,
            (
                experts * N_UP * H // 2,
                experts * N_UP * (H // 32),
                experts * H * KP // 2,
                experts * H * (KP // 32),
            ),
        ):
            check_tensor(plane, (size,), torch.uint8)

        grid = stream_grid(npu.current_stream())
        compiling_graph = npu.is_current_stream_capturing()
        if (tokens > TARGET_TOKENS and not self.draft and self.config.slices == 4
                and not compiling_graph and (tokens > 256 or grid.num_aic < 32)):
            from .prefill import run_prefill

            return run_prefill(hidden_states, topk_ids, topk_weights, weights, routed_scaling_factor, grid.num_aic)
        if compiling_graph and capture is None:
            raise ValueError("Pass a graph-specific capture token")
        config = FP4MoEConfig(
            slices=self.config.slices,
            pramp_mode=0,
            dn_pramp=self.config.dn_pramp,
            midu_bal=self.config.midu_bal,
            tsplit=self.config.tsplit,
            fast_gate=self.config.fast_gate,
        )
        single = compile_local_fp4(config, draft=self.draft, batched=False, grid=grid)
        batched = not self.draft and rows < tokens <= 2048 and not compiling_graph
        program = compile_local_fp4(config, draft=False, batched=True, grid=grid) if batched else single
        ids = topk_ids.to(torch.int64).contiguous()
        probabilities = topk_weights.float().contiguous()
        pad = -tokens % rows
        hidden = hidden_states
        if pad:
            hidden = F.pad(hidden, (0, 0, 0, pad))
            ids = F.pad(ids, (0, 0, 0, pad))
            pad_local_ids[(1,)](ids[-rows:], (rows - pad) * topk, self.draft, rows * topk)
            probabilities = F.pad(probabilities, (0, 0, 0, pad))

        def workspace(name: str, shape: tuple[int, ...], dtype: torch.dtype = torch.uint8) -> torch.Tensor:
            return self.scratch.empty(name, shape, device=hidden_states.device, dtype=dtype, capture=capture)

        routes, slices = rows * topk, config.slices
        before_prob = (
            workspace("fp4_activation", (rows * slices, H // 2)),
            workspace("fp4_scale", (rows * slices, H // 32)),
            w13,
            s13,
            workspace("up_partial", (routes * rows * slices, N_UP), torch.bfloat16),
            workspace("down_activation", (routes * 16, KP // 2)),
            workspace("down_scale", (routes * 16, 32)),
            w2,
            s2,
            workspace("down_partial", (4 * rows, H), torch.bfloat16),
        )
        dedup = workspace("dedup", (DEDUP_META_I32,), torch.int32)
        groups = (tokens + pad) // rows
        output = torch.empty_like(hidden)
        ids = ids.view(groups, routes)
        probabilities = probabilities.view(groups, routes)
        hidden_groups = hidden.view(groups, rows, H)
        output_groups = output.view(groups, rows, H)
        step = groups if batched else 1
        for start in range(0, groups, step):
            chunk = slice(start, start + step)
            program(
                ids[chunk],
                *before_prob,
                probabilities[chunk],
                dedup,
                output_groups[chunk],
                hidden_groups[chunk],
                float(routed_scaling_factor),
            )
        return output[:tokens]

    def run(
        self,
        hidden_states: torch.Tensor,
        weights: FP4MoEWeights,
        ubmem_ctx: UbMemWindowContext,
        *,
        mhc_mode: int = -1,
        mhc_inputs: MHCInputs | None = None,
        mhc_outputs: MHCOutputs | None = None,
        capture: Hashable | None = None,
        packed_activation: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Run local packed experts and TP8 reduce, or the fused W4B mHC tail."""
        t, experts, routes = (5, 128, 15) if self.draft else (6, 384, 36)
        if (hidden_states.shape, hidden_states.dtype) != ((t, H), torch.bfloat16):
            raise ValueError("FP4 expert input must be BF16 [T, 5120]")
        if ubmem_ctx.world_size != 8:
            raise ValueError("FP4 expert runner requires the TP8 Push-40 wire path")
        if mhc_mode not in (-1, 0, 2) or (mhc_mode >= 0 and (mhc_inputs is None or mhc_outputs is None)):
            raise ValueError("The selected mHC tail requires explicit input and output buffers")
        if (
            weights.shared_up is None
            or weights.shared_up_scale is None
            or weights.shared_down is None
            or weights.shared_down_scale is None
            or weights.gate is None
            or weights.text_bias is None
            or weights.visual_bias is None
            or weights.image_mask is None
        ):
            raise ValueError("Fused FP4 decode requires shared expert planes, gate, biases and mask")
        grid = stream_grid(torch.npu.current_stream())
        if packed_activation is None:
            import torch_npu

            packed_activation = torch_npu.npu_dynamic_mx_quant(
                hidden_states,
                dst_type=torch.float8_e4m3fn,
                scale_alg=0 if self.draft else 1,
            )
        x, scale = packed_activation
        device = hidden_states.device
        U, B, F = torch.uint8, torch.bfloat16, torch.float32
        slices = self.config.slices

        def scratch(name: str, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
            return self.scratch.empty(name, shape, device=device, dtype=dtype, capture=capture)

        output = torch.empty_like(hidden_states)
        local_arguments = (
            scratch("route_ids", (routes,), torch.int64),
            x.view(U).view(t, H),
            scale.view(U).view(t, H // 32),
            scratch("fp4_activation", (t * slices, H // 2), U),
            scratch("fp4_scale", (t * slices, H // 32), U),
            weights.w13,
            weights.s13,
            scratch("up_partial", (routes * t * slices, N_UP), B),
            scratch("down_activation", (routes * 16, KP // 2), U),
            scratch("down_scale", (routes * 16, 32), U),
            weights.w2,
            weights.s2,
            scratch("down_partial", (4 * t, H), B),
            scratch("probability", (routes,), F),
            weights.shared_up,
            weights.shared_up_scale,
            scratch("shared_partial", (4 * t, N_UP), F),
            scratch("shared_down_activation", (t, KP), U),
            scratch("shared_down_scale", (t, KP // 32), U),
            weights.shared_down,
            weights.shared_down_scale,
            scratch("shared", (t, H), B),
            scratch("dedup", (DEDUP_META_I32,), torch.int32),
            output,
            hidden_states,
            weights.gate,
            scratch("logits", (t, 8 * experts), F),
            weights.text_bias,
            weights.visual_bias,
            weights.image_mask.view(U),
            weights.multiplier,
        )
        wait_for_ubmem_producer()
        from ..fused_layer.w4b import compile_w4b_standalone

        if mhc_mode == -1:
            residual = scratch("unused_residual", (t, 4, H), B)
            mixes = scratch("unused_mixes", (t, 4), F)
            comb = scratch("unused_comb", (t, 4, 4), F)
            mhc_inputs = MHCInputs(
                residual,
                mixes,
                mixes,
                comb,
                scratch("unused_projection", (24, 4 * H), F),
                scratch("unused_scale", (3,), F),
                scratch("unused_base", (24,), F),
                scratch("unused_gamma", (H,), B),
                0.0,
                0.0,
            )
            mhc_outputs = MHCOutputs(
                residual,
                mixes,
                mixes,
                comb,
                output,
                scratch("unused_fp8", (t, H), torch.float8_e4m3fn),
                scratch("unused_gsf", (80 * t * 2,), U),
            )
        assert mhc_inputs is not None and mhc_outputs is not None

        scale_stride = mhc_outputs.fp8_scale.numel() // (H // 32) if mhc_mode == 2 else t
        spec = FusedLayerSpec(
            t,
            FrontEndKind.NONE,
            BackEndKind.W4A_N1_FULL,
            self.draft,
            quant_mode=0 if self.draft else 1,
            projection_stride=t,
            w4b_mhc_mode=mhc_mode,
            w4b_gsf_stride=scale_stride,
            fp4_moe=self.config,
        )
        compile_w4b_standalone(spec, grid)(
            *local_arguments,
            ubmem_ctx.window,
            ubmem_ctx.rank,
            mhc_inputs.residual,
            mhc_inputs.pre,
            mhc_inputs.post,
            mhc_inputs.comb,
            mhc_inputs.projection,
            mhc_inputs.scale,
            mhc_inputs.base,
            mhc_inputs.gamma,
            scratch("mhc", (8000,), F),
            mhc_outputs.residual,
            mhc_outputs.pre,
            mhc_outputs.post,
            mhc_outputs.comb,
            mhc_outputs.hidden,
            mhc_outputs.fp8,
            mhc_outputs.fp8_scale,
            mhc_inputs.norm_eps,
            mhc_inputs.hc_eps,
        )
        return mhc_outputs.hidden
