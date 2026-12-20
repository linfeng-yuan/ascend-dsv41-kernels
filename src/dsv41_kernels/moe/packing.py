# SPDX-License-Identifier: Apache-2.0
"""Pure-tensor TP8 MoE channel sharding, shared-expert packing, and weight binding."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from .tp8_fp4_runner import FP4MoEWeights, TP8FP4MoERunner, pack_w2_fp4, pack_w13_fp4

TP_SIZE = 8
INTERMEDIATE_SIZE = 2304
MX_GROUP = 32
UNIT_EXPONENT = 0x7F
HIDDEN_SIZE = 5120
LIVE_WIDTH = 288
PACKED_WIDTH = 320


@dataclass(frozen=True)
class TP8MoEShard:
    """One contiguous checkpoint span and its physical width on this rank."""

    start: int
    length: int
    width: int

    def __post_init__(self) -> None:
        if (
            self.start < 0
            or not 0 < self.length <= self.width
            or self.start + self.length > INTERMEDIATE_SIZE
            or self.start % MX_GROUP
            or self.length % MX_GROUP
            or self.width % (2 * MX_GROUP)
        ):
            raise ValueError(f"Invalid MXFP intermediate shard {self}")

    @classmethod
    def for_rank(cls, mode: str, rank: int, layer_idx: int) -> TP8MoEShard:
        if not 0 <= rank < TP_SIZE:
            raise ValueError(f"Invalid TP8 rank {rank}")
        if mode == "padded":
            return cls(288 * rank, 288, 320)
        if mode == "rotating":
            slot = (rank & 1) ^ (layer_idx & 1)
            width = 320 - 64 * slot
            return cls(576 * (rank // 2) + 320 * slot, width, width)
        raise ValueError(f"Unknown TP8 layout {mode!r}")

    def copy_slice(
        self,
        dst: torch.Tensor,
        src: torch.Tensor,
        *,
        bank: int | None,
        channels_per_element: int,
        scale: bool,
    ) -> None:
        """Copy one TP8 channel slice into destination with neutral padding."""
        dim = 1 if bank is None else 0
        width = self.width // channels_per_element
        if bank is not None:
            dst = dst.narrow(0, bank * width, width)
        expected = list(dst.shape)
        expected[dim] = INTERMEDIATE_SIZE // channels_per_element
        if dst.shape[dim] != width or list(src.shape) != expected:
            raise ValueError(f"Expected full TP8 checkpoint tensor {expected}, got {list(src.shape)}")

        length = self.length // channels_per_element
        src = src.narrow(dim, self.start // channels_per_element, length)
        if scale and src.dtype == torch.float32:
            src = ((src.view(torch.int32) >> 23) & 0xFF).to(torch.uint8)
        if src.element_size() != 1 or dst.element_size() != 1:
            raise ValueError(f"Expected packed MX bytes, got {src.dtype} -> {dst.dtype}")
        dst = dst.view(torch.uint8)
        dst.narrow(dim, 0, length).copy_(src.view(torch.uint8))
        if length < width:
            dst.narrow(dim, length, width - length).fill_(UNIT_EXPONENT if scale else 0)


def pack_routed_fp4_inplace(
    w13_weight: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_weight: torch.Tensor,
    w2_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack routed FP4 weights and scales for single-copy TP8 execution."""
    if any(t.device.type != "npu" or t.element_size() != 1 for t in (w13_weight, w13_scale, w2_weight, w2_scale)):
        raise ValueError("TP8 MXFP4 requires byte-packed NPU checkpoint weights and scales")
    w13_p, s13_p = pack_w13_fp4(w13_weight, w13_scale)
    w2_p, s2_p = pack_w2_fp4(w2_weight, w2_scale)
    return w13_p, s13_p, w2_p, s2_p


def _pack_shared_projection(
    weight: torch.Tensor, scale: torch.Tensor, *, up: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    import torch_npu

    w_src = weight.detach()
    if torch_npu.get_npu_format(w_src) != 2:
        w_src = torch_npu.npu_format_cast(w_src.view(torch.uint8), 2)
    w = w_src.T.contiguous().view(torch.uint8)
    s = scale.detach().transpose(0, 1).contiguous().view(torch.uint8)
    n, k, tile = (576, HIDDEN_SIZE, 96) if up else (HIDDEN_SIZE, PACKED_WIDTH, 160)
    if up:
        w = torch.cat(tuple(block[:LIVE_WIDTH] for block in w.split(PACKED_WIDTH)))
        s = torch.cat(tuple(block[:LIVE_WIDTH] for block in s.split(PACKED_WIDTH)))
    return (
        w.reshape(n // tile, tile, k // 32, 32).transpose(1, 2).contiguous().view(-1),
        s.reshape(n // tile, tile, k // 64, 2).transpose(1, 2).contiguous().view(-1),
    )


def bind_fp4_moe_weights(
    routed_planes: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    shared_up: tuple[torch.Tensor, torch.Tensor],
    shared_down: tuple[torch.Tensor, torch.Tensor],
    gate_weight: torch.Tensor,
    text_bias: torch.Tensor | None,
    visual_bias: torch.Tensor | None,
    multiplier: float,
    num_routed_experts: int,
    hidden: torch.Tensor,
    image_mask: torch.Tensor | None,
    *,
    cache_owner: Any = None,
) -> FP4MoEWeights | None:
    """Validate, cache-pack shared/gate tensors, and return FP4MoEWeights."""
    if (
        text_bias is None
        or gate_weight.dtype != torch.bfloat16
        or gate_weight.shape != (num_routed_experts, HIDDEN_SIZE)
        or text_bias.dtype != torch.float32
        or text_bias.device != hidden.device
        or gate_weight.device != hidden.device
        or (visual_bias is not None and image_mask is None)
        or (image_mask is not None and (image_mask.shape != (hidden.shape[0],) or image_mask.device != hidden.device))
    ):
        return None
    up_w, up_s = shared_up
    down_w, down_s = shared_down
    sh_id = tuple((id(w), w.data_ptr(), None if w.is_inference() else w._version) for w in (up_w, down_w, up_s, down_s))
    sh_cached = getattr(cache_owner, "_tp8_shared_packed", None) if cache_owner is not None else None
    if sh_cached is None or sh_cached[0] != sh_id:
        import torch_npu

        if torch_npu.npu.is_current_stream_capturing():
            return None
        if up_w.shape != (HIDDEN_SIZE, 2 * PACKED_WIDTH) or down_w.shape != (PACKED_WIDTH, HIDDEN_SIZE):
            return None
        sh_cached = (
            sh_id,
            (*_pack_shared_projection(up_w, up_s, up=True), *_pack_shared_projection(down_w, down_s, up=False)),
        )
        if cache_owner is not None:
            cache_owner._tp8_shared_packed = sh_cached

    g_id = (id(gate_weight), gate_weight.data_ptr(), None if gate_weight.is_inference() else gate_weight._version)
    g_cached = getattr(cache_owner, "_tp8_gate_packed", None) if cache_owner is not None else None
    if g_cached is None or g_cached[0] != g_id:
        import torch_npu

        if torch_npu.npu.is_current_stream_capturing():
            return None
        gw = gate_weight.detach()
        if torch_npu.get_npu_format(gw) != 2:
            gw = torch_npu.npu_format_cast(gw, 2)
        g_cached = (g_id, gw.contiguous())
        if cache_owner is not None:
            cache_owner._tp8_gate_packed = g_cached

    if image_mask is None:
        mask = hidden.new_zeros((hidden.shape[0],), dtype=torch.uint8)
    elif image_mask.dtype in (torch.uint8, torch.bool):
        mask = image_mask.contiguous().view(torch.uint8)
    else:
        mask = image_mask.to(torch.uint8).contiguous()
    visual = text_bias if visual_bias is None else visual_bias
    return FP4MoEWeights(
        *routed_planes,
        *sh_cached[1],
        g_cached[1],
        text_bias.detach(),
        visual.detach(),
        mask,
        multiplier,
    )


def run_standalone_fp4_moe(
    runner: TP8FP4MoERunner,
    hidden: torch.Tensor,
    weights: FP4MoEWeights,
    ubmem_ctx: Any,
    *,
    capture: Any = None,
    packed_activation: tuple[torch.Tensor, torch.Tensor] | None = None,
    mhc_inputs: Any = None,
):
    """Run standalone TP8 FP4 MoE (mhc_mode=-1) or fused MoE+mHC (mhc_mode=0)."""
    if mhc_inputs is None:
        return runner.run(hidden, weights, ubmem_ctx, mhc_mode=-1, capture=capture, packed_activation=packed_activation)
    from ..fused_layer.adapters import make_mhc_outputs

    mhc_out = make_mhc_outputs(hidden, next_layer=True)
    runner.run(
        hidden,
        weights,
        ubmem_ctx,
        mhc_mode=0,
        mhc_inputs=mhc_inputs,
        mhc_outputs=mhc_out,
        capture=capture,
        packed_activation=packed_activation,
    )
    return mhc_out.residual, mhc_out.hidden, mhc_out.pre, mhc_out.post, mhc_out.comb


def _is_internal_npu_format(tensor: torch.Tensor) -> bool:
    if tensor.device.type != "npu":
        return False
    import torch_npu

    return int(torch_npu.get_npu_format(tensor)) not in (0, 2)


def try_mxfp8_odd_k_linear(
    x: torch.Tensor, weight: Any = None, scale: Any = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None:
    """Validate 6-row draft MXFP8 linear inputs and dispatch run_mxfp8_odd_k_linear."""
    if (
        x.ndim != 2
        or x.shape[0] != 6
        or x.dtype != torch.bfloat16
        or x.device.type != "npu"
        or not x.is_contiguous()
        or _is_internal_npu_format(x)
    ):
        return None
    from .mxfp8_linear import run_mxfp8_odd_k_linear

    if x.shape[1] == 15360:
        return run_mxfp8_odd_k_linear(x)
    if (
        not isinstance(weight, torch.Tensor)
        or not isinstance(scale, torch.Tensor)
        or weight.shape != (5120, 1536)
        or weight.dtype != torch.float8_e4m3fn
        or weight.device != x.device
        or not weight.T.is_contiguous()
        or scale.shape != (80, 1536, 2)
        or scale.dtype != torch.uint8
        or scale.device != x.device
        or not scale.transpose(0, 1).is_contiguous()
        or _is_internal_npu_format(weight)
        or _is_internal_npu_format(scale)
    ):
        return None
    return run_mxfp8_odd_k_linear(x, weight.T, scale.transpose(0, 1))
