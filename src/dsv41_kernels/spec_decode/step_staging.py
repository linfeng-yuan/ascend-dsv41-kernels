# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Fixed one-request, five-draft staging with caller-owned persistent tensors."""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from .._internal.checks import check_device, check_tensor


@triton.jit
def _opt41_stage_draft(
    mapping,
    sampled,
    num_sampled,
    num_rejected,
    computed,
    last,
    bins,
    history,
    total,
    prefill,
    temperature,
    seeds,
    positions,
    block_table,
    aux0,
    aux1,
    aux2,
    query_ids,
    query_pos,
    query_start,
    query_lens,
    query_slots,
    query_padding,
    context_pos,
    context_slots,
    sample_idx,
    sample_pos,
    sample_req,
    out_temp,
    out_seeds,
    staging,
    MAX_REQ: tl.constexpr,
    MAX_TOKEN: tl.constexpr,
    MAX_LEN: tl.constexpr,
    MASK_ID: tl.constexpr,
    PAGE: tl.constexpr,
    STRIDE: tl.constexpr,
    PAGES: tl.constexpr,
    HIST: tl.constexpr,
    BINS: tl.constexpr,
    PAD_SLOT_ID: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid < 54:
        # Stage the three [6, 5120] planes as [6, 15360] without arithmetic.
        row = pid // 9
        layer = (pid // 3) % 3
        col = (pid % 3) * 2048 + tl.arange(0, 2048)
        off = row * 5120 + col
        if layer == 0:
            value = tl.load(aux0 + off, mask=col < 5120, other=0)
        elif layer == 1:
            value = tl.load(aux1 + off, mask=col < 5120, other=0)
        else:
            value = tl.load(aux2 + off, mask=col < 5120, other=0)
        tl.store(staging + row * 15360 + layer * 5120 + col, value, mask=col < 5120)
        return

    req = tl.load(mapping).to(tl.int32)
    ns = tl.load(num_sampled)
    nr = tl.load(num_rejected)
    valid = 6 - nr
    if pid == 54:
        prior = tl.load(total + req)
        lane = tl.arange(0, 8)
        ids = tl.load(sampled + lane, mask=lane < ns, other=0)
        tl.store(history + req * HIST + prior + lane, ids, mask=lane < ns)
        if ns > 0:
            tl.store(last + req, tl.load(sampled + ns - 1))
            tl.store(total + req, prior + ns)
        if valid != 0:
            tl.store(computed + req, tl.load(computed + req) + valid)
    elif pid == 55:
        lane = tl.arange(0, 8)
        pos = tl.load(positions + lane, mask=lane < valid, other=0)
        page = tl.load(block_table + tl.minimum(pos // PAGE, PAGES - 1), mask=lane < valid, other=0)
        slot = tl.where((lane < valid) & (page != 0), page.to(tl.int64) * STRIDE + pos % PAGE, PAD_SLOT_ID)
        tl.store(context_pos + lane, pos, mask=lane < 6)
        tl.store(context_slots + lane, slot, mask=lane < 6)
    elif pid == 56:
        # Read the accepted token directly. Its persistent copy is a sibling program's output.
        if ns > 0:
            bonus = tl.load(sampled + ns - 1).to(tl.int32)
        else:
            bonus = tl.load(prefill + req).to(tl.int32)
        lane = tl.arange(0, 8)
        base = tl.load(positions + tl.maximum(valid - 1, 0)) + (valid > 0).to(tl.int64)
        pos = base + lane
        page = tl.load(block_table + tl.minimum(pos // PAGE, PAGES - 1), mask=(lane < 5) & (pos < MAX_LEN), other=0)
        slot = tl.where((pos < MAX_LEN) & (page != 0), page.to(tl.int64) * STRIDE + pos % PAGE, PAD_SLOT_ID)
        tl.store(query_ids + lane, tl.where(lane == 0, bonus, MASK_ID), mask=lane < 5)
        tl.store(query_pos + lane, tl.minimum(pos, MAX_LEN - 1), mask=lane < 5)
        tl.store(query_slots + lane, slot, mask=lane < 5)
        tl.store(out_temp + req, tl.load(temperature + req))
        tl.store(out_seeds + req, tl.load(seeds + req))
        sample = tl.arange(0, 64)
        tl.store(sample_idx + sample, tl.where(sample < 5, sample, 0), mask=sample < MAX_REQ * 5)
        tl.store(sample_pos + sample, tl.where(sample < 5, base + 1 + sample, 0), mask=sample < MAX_REQ * 5)
        tl.store(sample_req + sample, tl.where(sample < 5, req, -1), mask=sample < MAX_REQ * 5)
        tl.store(query_start + lane, tl.where(lane == 0, 0, 5), mask=lane <= MAX_REQ)
        tl.store(query_lens + lane, tl.where(lane == 0, tl.minimum(base + 5, MAX_LEN), 0), mask=lane < MAX_REQ)
    elif pid == 57:
        pad = tl.arange(0, 2048)
        tl.store(query_slots + 5 + pad, PAD_SLOT_ID, mask=pad + 5 < MAX_TOKEN)
        tl.store(query_padding + pad, pad >= 5, mask=pad < MAX_TOKEN)
    else:
        # Only the first occurrence of each token updates its bin. This retains
        # the multiplicity of repeated IDs without inter-program atomics.
        i = pid - 58
        if i < ns:
            token = tl.load(sampled + i)
            lane = tl.arange(0, 8)
            values = tl.load(sampled + lane, mask=lane < ns, other=-1)
            match = (lane < ns) & (values == token)
            if tl.sum((match & (lane < i)).to(tl.int32), 0) == 0:
                ptr = bins + req * BINS + token
                tl.store(ptr, tl.load(ptr) + tl.sum(match.to(tl.int32), 0))


@triton.jit
def _opt41_target_inputs(
    mapping,
    computed,
    last,
    drafts,
    prefill,
    pos,
    seq_lens,
    ids,
    padding,
    logits,
    ROWS: tl.constexpr,
):
    lane = tl.arange(0, 8)
    req = tl.load(mapping)
    start = tl.load(computed + req)
    prompt = tl.load(prefill + req)
    token = tl.load(last + req)
    draft = tl.load(drafts + req * 5 + lane, mask=lane < 5, other=-1)
    tl.store(pos + lane, start + lane, mask=lane < 6)
    tl.store(seq_lens + lane, tl.where(lane == 0, start + 6, 0), mask=lane < ROWS)
    tl.store(logits + lane, lane, mask=lane < 6)
    tl.store(padding + lane, False, mask=lane < 6)
    # Preserve partially prefetched prompts even when they are scheduled as decode.
    tl.store(ids, token, mask=start >= prompt)
    tl.store(ids + lane + 1, draft, mask=(lane < 5) & (start + 6 > prompt))


@dataclass(frozen=True, slots=True)
class DraftStage:
    """Persistent device buffers for the single-request target-to-draft transition.

    The host supplies a valid mapping, enough remaining history, and one block
    table for the active request. Only tensor addresses are passed to the
    fused verification program. Do not rebind storage while graphs are live.
    """

    computed: torch.Tensor
    last: torch.Tensor
    bins: torch.Tensor
    history: torch.Tensor
    total: torch.Tensor
    next_prefill: torch.Tensor
    temperature: torch.Tensor
    block_table: torch.Tensor
    aux: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    query_ids: torch.Tensor
    query_pos: torch.Tensor
    query_start: torch.Tensor
    query_lens: torch.Tensor
    query_slots: torch.Tensor
    query_padding: torch.Tensor
    context_pos: torch.Tensor
    context_slots: torch.Tensor
    sample_idx: torch.Tensor
    sample_pos: torch.Tensor
    sample_req: torch.Tensor
    out_temp: torch.Tensor
    out_seeds: torch.Tensor
    staging: torch.Tensor
    mask_id: int
    page_size: int
    block_stride: int
    max_len: int
    max_reqs: int = 4
    max_tokens: int = 2048
    pad_slot_id: int = -1

    def _operands(self, ref: torch.Tensor) -> tuple[torch.Tensor, ...]:
        n = self.max_reqs
        t = self.max_tokens
        if not 1 <= n <= 7 or not 6 <= t <= 2048 or min(self.max_len, self.page_size, self.block_stride) <= 0:
            raise ValueError("Invalid fixed decode capacities")
        if (
            self.history.shape != (n, self.max_len)
            or self.bins.shape != (n, 129280)
            or self.block_table.ndim != 2
            or not self.block_table.numel()
            or self.staging.shape[1:] != (15360,)
            or len(self.aux) != 3
            or any(x.shape[1:] != (5120,) for x in self.aux)
        ):
            raise ValueError("Invalid request state, block table or auxiliary plane layout")
        tensors = (
            self.computed,
            self.last,
            self.bins,
            self.history,
            self.total,
            self.next_prefill,
            self.temperature,
            self.block_table,
            *self.aux,
            self.query_ids,
            self.query_pos,
            self.query_start,
            self.query_lens,
            self.query_slots,
            self.query_padding,
            self.context_pos,
            self.context_slots,
            self.sample_idx,
            self.sample_pos,
            self.sample_req,
            self.out_temp,
            self.out_seeds,
            self.staging,
        )
        i, i64, f, bf = torch.int32, torch.int64, torch.float32, torch.bfloat16
        types = (i, i64, i, i, i, i, f, i, bf, bf, bf, i, i64, i, i, i, torch.bool, i64, i, i64, i64, i64, f, i64, bf)
        sizes = (
            n,
            n,
            n * 129280,
            n * self.max_len,
            n,
            n,
            n,
            1,
            30720,
            30720,
            30720,
            5,
            5,
            n + 1,
            n,
            t,
            t,
            6,
            6,
            n * 5,
            n * 5,
            n * 5,
            n,
            n,
            92160,
        )
        check_device(ref, *tensors)
        for tensor, dtype, size in zip(tensors, types, sizes, strict=True):
            check_tensor(tensor, dtype=dtype)
            if tensor.numel() < size:
                raise ValueError(f"Staging buffer needs at least {size} elements")
        return tensors

    def fused_arguments(self, ref: torch.Tensor) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Validate the 4-request, 2048-token fused ABI and return spec and pointers."""
        if (self.max_reqs, self.max_tokens, self.max_len, self.pad_slot_id) != (4, 2048, 32768, -1):
            raise ValueError("Fused verification requires the fixed 4x32768 request layout")
        pointers = tuple(t.data_ptr() for t in self._operands(ref))
        if any(pointers[i] % 32 for i in (8, 9, 10, 15, 16, 24)):
            raise ValueError("Fused staging requires 32-byte DMA alignment")
        config = (
            self.mask_id,
            self.page_size,
            self.block_stride,
            self.block_table.stride(0),
            self.max_len,
            self.history.stride(0),
            self.bins.stride(0),
        )
        return config, pointers


def run_opt41_target_staging(
    mapping: torch.Tensor,
    computed: torch.Tensor,
    last: torch.Tensor,
    drafts: torch.Tensor,
    prefill: torch.Tensor,
    positions: torch.Tensor,
    seq_lens: torch.Tensor,
    ids: torch.Tensor,
    padding: torch.Tensor,
) -> torch.Tensor | None:
    """Stage 1+5 tokens into caller buffers and return six int64 logits indices.

    Unsupported layouts return None before any write, allowing the host's
    general preparation path to handle the request.
    """
    if (
        positions.device.type != "npu"
        or not 1 <= seq_lens.numel() <= 8
        or mapping.numel() != 1
        or drafts.ndim != 2
        or drafts.shape[1] != 5
        or last.shape != (drafts.shape[0], 1)
        or min(positions.numel(), ids.numel(), padding.numel()) < 6
        or min(computed.numel(), prefill.numel()) < drafts.shape[0]
    ):
        return None
    for tensor in (mapping, computed, last, drafts, prefill, positions, seq_lens, ids, padding):
        if not tensor.is_contiguous() or tensor.device != positions.device:
            return None
    logits = torch.empty(6, device=positions.device, dtype=torch.int64)
    _opt41_target_inputs[(1,)](
        mapping, computed, last, drafts, prefill, positions, seq_lens, ids, padding, logits, seq_lens.numel()
    )
    return logits


def run_opt41_draft_staging(
    mapping: torch.Tensor,
    sampled: torch.Tensor,
    num_sampled: torch.Tensor,
    num_rejected: torch.Tensor,
    seeds: torch.Tensor,
    positions: torch.Tensor,
    *,
    stage: DraftStage,
) -> None:
    """Update persistent counts and bins, then publish the next five draft rows.

    Use only on the unpadded single-request path when fused verification
    has not already staged this step. All integer counts stay on device.
    """
    check_device(sampled, mapping, num_sampled, num_rejected, seeds, positions)
    check_tensor(sampled, (1, 6), torch.int64)
    if mapping.dtype not in (torch.int32, torch.int64) or mapping.shape != (1,):
        raise ValueError("Expected one request mapping")
    check_tensor(num_sampled, (1,), torch.int32)
    check_tensor(num_rejected, (1,), torch.int32)
    check_tensor(positions, dtype=torch.int64)
    check_tensor(seeds, dtype=torch.int64)
    if positions.numel() < 6 or seeds.numel() < stage.max_reqs:
        raise ValueError("Insufficient positions or request seeds")
    args = stage._operands(sampled)
    _opt41_stage_draft[(64,)](
        mapping,
        sampled,
        num_sampled,
        num_rejected,
        *args[:7],
        seeds,
        positions,
        *args[7:],
        stage.max_reqs,
        stage.max_tokens,
        stage.max_len,
        stage.mask_id,
        stage.page_size,
        stage.block_stride,
        stage.block_table.stride(0),
        stage.history.stride(0),
        stage.bins.stride(0),
        stage.pad_slot_id,
    )
