# SPDX-License-Identifier: Apache-2.0
"""Immutable compile choices and tensor bindings for TP8 decoder fusion."""

from dataclasses import dataclass
from enum import Enum

import torch

from ..moe.config import FP4MoEConfig


class FrontEndKind(Enum):
    """Projection and attention work owned by the fused dispatch."""

    NONE = "none"
    MLA_ONLY = "mla_only"
    R21_MLA = "r21_mla"
    SOURCE_CONSUMER_SHORT = "consumer_short"


class BackEndKind(Enum):
    """Fused output projection and optional expert work."""

    W4A_ONLY = "w4a_only"
    W4A_N1_HEAD = "w4a_n1_head"
    W4A_N1_FULL = "w4a_n1_full"


@dataclass(frozen=True, slots=True)
class FusedLayerSpec:
    """Fixed specialization for a five-row draft or six-row target graph."""

    num_tokens: int
    front_end: FrontEndKind
    back_end: BackEndKind
    swa_only: bool
    quant_mode: int = 1
    projection_stride: int = 6
    w4b_mhc_mode: int = 2
    w4b_gsf_stride: int = 6
    w4a_plinear: bool = True
    w4a_front_prefetch: bool = True
    n1_sh_early: bool = False
    w4b_zb_ll: bool = False
    fp4_moe: FP4MoEConfig = FP4MoEConfig()
    consumer_pages: int = 0
    consumer_pitch: int = 0
    consumer_capacity: int = 0
    consumer_dtype: torch.dtype = torch.bfloat16
    poll_pause_cycles: int = 8

    def __post_init__(self) -> None:
        if not isinstance(self.front_end, FrontEndKind) or not isinstance(self.back_end, BackEndKind):
            raise TypeError("Use FrontEndKind and BackEndKind")
        if self.num_tokens not in (5, 6) or self.quant_mode not in (0, 1):
            raise ValueError("Expected five or six rows and quantization mode 0 or 1")
        if not self.w4a_plinear or self.w4b_zb_ll:
            raise ValueError("Delivery W4A requires PLINEAR and delivery W4B requires the Push-40 barrier")
        if self.front_end in (FrontEndKind.R21_MLA, FrontEndKind.SOURCE_CONSUMER_SHORT):
            if self.projection_stride not in (self.num_tokens, 32):
                raise ValueError("Projection scale stride must match the row count or be 32")
        if self.front_end is not FrontEndKind.NONE and not self.w4a_front_prefetch:
            raise ValueError("MLA fusion requires retained WO_A prefetch")
        if self.num_tokens == 5 and self.front_end is not FrontEndKind.NONE and not self.swa_only:
            raise ValueError("The five-row draft fusion only supports SWA")
        if self.back_end is BackEndKind.W4A_N1_HEAD and (self.num_tokens, self.quant_mode) != (6, 1):
            raise ValueError("N1 head requires six rows and quantized output")
        if self.back_end is BackEndKind.W4A_N1_FULL:
            if (self.num_tokens, self.quant_mode) not in ((6, 1), (5, 0)):
                raise ValueError("N1 full requires six quantized target rows or five draft rows")
            if self.w4b_mhc_mode not in (-1, 0, 2) or self.w4b_gsf_stride not in (self.num_tokens, 32):
                raise ValueError("Invalid W4B mHC mode or scale stride")
        if self.front_end is FrontEndKind.SOURCE_CONSUMER_SHORT:
            if (self.num_tokens, self.swa_only, self.back_end, self.w4b_mhc_mode, self.w4b_gsf_stride) != (
                6,
                False,
                BackEndKind.W4A_N1_FULL,
                2,
                6,
            ):
                raise ValueError("The short C1 consumer requires the six-row FullMLA N1-Full variant")
            if min(self.consumer_pages, self.consumer_pitch, self.consumer_capacity) <= 0:
                raise ValueError("A C1 short consumer requires a valid cache layout")
            if self.consumer_dtype not in (torch.int32, torch.int64):
                raise ValueError("C1 positions must be INT32 or INT64")
        if not 0 <= self.poll_pause_cycles < 2**31:
            raise ValueError("Polling pause must be a nonnegative INT32")


@dataclass(frozen=True, slots=True)
class W4AInputs:
    """W4A input, output-weight planes and caller-owned WO_A/WO_B scratch."""

    attention: torch.Tensor
    cosine: torch.Tensor
    sine: torch.Tensor
    woa: torch.Tensor
    woa_scale: torch.Tensor
    wob: torch.Tensor
    wob_scale: torch.Tensor
    rope_quant: torch.Tensor
    rope_scale: torch.Tensor
    scale_staging: torch.Tensor
    woa_quant: torch.Tensor
    woa_quant_scale: torch.Tensor


@dataclass(frozen=True, slots=True)
class MLATensors:
    """Inputs to compact32 MLA or swa32 with explicit address workspace."""

    query: torch.Tensor | None
    ori_kv: torch.Tensor
    ori_indices: torch.Tensor
    ori_table: torch.Tensor
    ori_lengths: torch.Tensor
    sinks: torch.Tensor
    cu: torch.Tensor
    metadata: torch.Tensor
    workspace: torch.Tensor
    cmp_kv: torch.Tensor | None
    cmp_indices: torch.Tensor | None
    cmp_table: torch.Tensor | None
    cmp_lengths: torch.Tensor | None
    scale: float
    batch_consistency: int
    address_workspace: torch.Tensor


@dataclass(frozen=True, slots=True)
class FusedAttentionBundle:
    """Attention output for standalone W4A, or inputs for its fused MLA producer."""

    w4a: W4AInputs
    mla: MLATensors | None = None


@dataclass(frozen=True, slots=True)
class MHCInputs:
    """Residual state, four-way mixing coefficients and normalization weights."""

    residual: torch.Tensor
    pre: torch.Tensor
    post: torch.Tensor
    comb: torch.Tensor
    projection: torch.Tensor
    scale: torch.Tensor
    base: torch.Tensor
    gamma: torch.Tensor
    norm_eps: float
    hc_eps: float


@dataclass(frozen=True, slots=True)
class MHCOutputs:
    """Caller-owned residual, mixing state and normalized BF16/FP8 outputs."""

    residual: torch.Tensor
    pre: torch.Tensor
    post: torch.Tensor
    comb: torch.Tensor
    hidden: torch.Tensor
    fp8: torch.Tensor
    fp8_scale: torch.Tensor


@dataclass(frozen=True, slots=True)
class FusedMHCBundle:
    """W4A mHC arguments and scratch reused by the W4B tail."""

    inputs: MHCInputs
    outputs: MHCOutputs
    scratch: torch.Tensor


@dataclass(frozen=True, slots=True)
class MoEHeadTensors:
    """TP8 router/shared-UP weights, route outputs, and prepacked FP4 inputs."""

    gate: torch.Tensor
    text_bias: torch.Tensor
    visual_bias: torch.Tensor
    image_mask: torch.Tensor
    shared_up: torch.Tensor
    shared_up_scale: torch.Tensor
    multiplier: float
    logits: torch.Tensor
    ids: torch.Tensor
    probabilities: torch.Tensor
    dedup_meta: torch.Tensor
    fp4_activation: torch.Tensor
    fp4_scale: torch.Tensor
    shared_up_partial: torch.Tensor


@dataclass(frozen=True, slots=True)
class MoEBodyTensors:
    """Packed routed/shared expert weights plus FP4 intermediate buffers."""

    routed_up: torch.Tensor
    routed_up_scale: torch.Tensor
    up_partial: torch.Tensor
    down_activation: torch.Tensor
    down_activation_scale: torch.Tensor
    routed_down: torch.Tensor
    routed_down_scale: torch.Tensor
    down_partial: torch.Tensor
    shared_activation: torch.Tensor
    shared_activation_scale: torch.Tensor
    shared_down: torch.Tensor
    shared_down_scale: torch.Tensor
    shared: torch.Tensor
    out: torch.Tensor


@dataclass(frozen=True, slots=True)
class FusedMoEBundle:
    """N1 head and optional N1-Full expert and following mHC buffers."""

    head: MoEHeadTensors
    body: MoEBodyTensors | None = None
    next_inputs: MHCInputs | None = None
    next_outputs: MHCOutputs | None = None


@dataclass(frozen=True, slots=True)
class R21FrontBundle:
    """R21 projection tensors ordered identically to the standalone prelude ABI."""

    activation: torch.Tensor
    activation_scale: torch.Tensor
    qkv_weight: torch.Tensor
    qkv_scale: torch.Tensor
    q_gamma: torch.Tensor
    kv_gamma: torch.Tensor
    qb_weight: torch.Tensor
    qb_scale: torch.Tensor
    cosine: torch.Tensor
    sine: torch.Tensor
    slots: torch.Tensor
    cache: torch.Tensor
    combined: torch.Tensor
    scale_staging: torch.Tensor
    quantized_q: torch.Tensor
    q_scale: torch.Tensor
    normalized_q: torch.Tensor
    query: torch.Tensor
    gap_units: int
    q_eps: float
    kv_eps: float


@dataclass(frozen=True, slots=True)
class ConsumerShortFrontBundle:
    """Short C1 visibility binding. The scheduler must enforce this on each replay."""

    projection: R21FrontBundle
    positions: torch.Tensor
    cu: torch.Tensor
    used: torch.Tensor
    indices: torch.Tensor
    lengths: torch.Tensor
    cpu_upper_bound: int

    def __post_init__(self) -> None:
        if not 6 <= self.cpu_upper_bound <= 512:
            raise ValueError("The short C1 graph requires a scheduler upper bound from 6 to 512")


@dataclass(frozen=True, slots=True)
class FusedLayerResult:
    """Views of outputs populated by a single device dispatch."""

    attention: torch.Tensor
    mhc: MHCOutputs
    expert_output: torch.Tensor | None
    next_mhc: MHCOutputs | None
