# Adapt from https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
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
"""Local rejection tests and TP8 distributed greedy resolution."""

import torch
import triton
import triton.language as tl

from .._internal.checks import check_device, check_tensor
from .._internal.programs import device_program
from .._internal.sampling import _TL_RAND_MIN, spec_step_seed
from ..comm import UbMemWindowContext
from ..comm.config import GREEDY_INBOX_OFFSET, WORLD_SIZE


@triton.jit
def _compute_global_lse(
    local_max_ptr,
    local_max_stride,
    local_sumexp_ptr,
    local_sumexp_stride,
    logit_idx,
    vocab_num_blocks,
    PADDED_VOCAB_NUM_BLOCKS: tl.constexpr,
):
    blocks = tl.arange(0, PADDED_VOCAB_NUM_BLOCKS)
    blocks_mask = blocks < vocab_num_blocks
    maxes = tl.load(
        local_max_ptr + logit_idx * local_max_stride + blocks,
        mask=blocks_mask,
        other=float("-inf"),
    )
    sumexps = tl.load(
        local_sumexp_ptr + logit_idx * local_sumexp_stride + blocks,
        mask=blocks_mask,
        other=0.0,
    )
    global_max = tl.max(maxes, axis=0)
    global_lse = global_max + tl.log(tl.sum(sumexps * tl.exp(maxes - global_max)))
    return global_lse


@triton.jit
def _compute_global_residual_mass(
    local_residual_mass_ptr,
    local_residual_mass_stride,
    prefix_joint_ratio,
    target_logits_ptr,
    target_logits_stride,
    target_local_max_ptr,
    target_local_max_stride,
    target_local_sumexp_ptr,
    target_local_sumexp_stride,
    draft_token,
    logit_idx,
    vocab_num_blocks,
    PADDED_VOCAB_NUM_BLOCKS: tl.constexpr,
    HAS_DRAFT_LOGITS: tl.constexpr,
):
    if HAS_DRAFT_LOGITS:
        blocks = tl.arange(0, PADDED_VOCAB_NUM_BLOCKS)
        mask = blocks < vocab_num_blocks
        partials = tl.load(
            local_residual_mass_ptr + logit_idx * local_residual_mass_stride + blocks,
            mask=mask,
            other=0.0,
        )
        return tl.sum(partials, axis=0)
    else:
        # One-hot draft. M_s is a point mass at this draft token
        # so the residual mass reduces to the closed form:
        #   p * (1 - M_b(draft_token)).
        target_lse = _compute_global_lse(
            target_local_max_ptr,
            target_local_max_stride,
            target_local_sumexp_ptr,
            target_local_sumexp_stride,
            logit_idx,
            vocab_num_blocks,
            PADDED_VOCAB_NUM_BLOCKS,
        )
        target_logit = tl.load(
            target_logits_ptr + logit_idx * target_logits_stride + draft_token,
        ).to(tl.float32)
        m_b = tl.exp(target_logit - target_lse)
        return prefix_joint_ratio * (1.0 - m_b)


@triton.jit
def _compute_entropy_threshold(
    entropy_partials_ptr,
    target_local_sumexp_stride,
    logit_idx,
    vocab_num_blocks,
    PADDED_VOCAB_NUM_BLOCKS: tl.constexpr,
    POSTERIOR_THRESHOLD: tl.constexpr,
    POSTERIOR_ALPHA: tl.constexpr,
):
    threshold = POSTERIOR_THRESHOLD
    if POSTERIOR_ALPHA > 0:
        blocks = tl.arange(0, PADDED_VOCAB_NUM_BLOCKS)
        entropy = tl.sum(
            tl.load(
                entropy_partials_ptr + logit_idx * target_local_sumexp_stride + blocks,
                mask=blocks < vocab_num_blocks,
                other=0.0,
            ),
            0,
        )
        threshold = tl.minimum(tl.exp(-entropy * POSTERIOR_ALPHA), POSTERIOR_THRESHOLD)
    return threshold


@triton.jit
def _entropy_verify(
    entropy_partials_ptr,
    target_local_sumexp_stride,
    logit_idx,
    vocab_num_blocks,
    target_log_prob,
    draft_log_prob,
    u,
    PADDED_VOCAB_NUM_BLOCKS: tl.constexpr,
    POSTERIOR_THRESHOLD: tl.constexpr,
    POSTERIOR_ALPHA: tl.constexpr,
):
    threshold = _compute_entropy_threshold(
        entropy_partials_ptr,
        target_local_sumexp_stride,
        logit_idx,
        vocab_num_blocks,
        PADDED_VOCAB_NUM_BLOCKS,
        POSTERIOR_THRESHOLD,
        POSTERIOR_ALPHA,
    )
    target_prob = tl.exp(target_log_prob)
    draft_prob = tl.exp(draft_log_prob)
    valid_prob = draft_prob > 0.0
    return valid_prob & (target_prob / tl.where(valid_prob, draft_prob, 1.0) >= threshold * u)


@triton.jit
def _probabilistic_rejection_kernel(
    # [num_reqs, num_speculative_steps + 1]
    sampled_ptr,
    sampled_stride,
    # [num_reqs]
    rejected_steps_ptr,
    # [num_reqs]
    target_rejected_logsumexp_ptr,
    # [num_reqs]
    draft_rejected_logsumexp_ptr,
    # [num_logits, V]
    target_logits_ptr,
    target_logits_stride,
    # [num_logits, num_blocks]
    target_local_argmax_ptr,
    target_local_argmax_stride,
    # [num_logits, num_blocks]
    target_local_max_ptr,
    target_local_max_stride,
    # [num_logits, num_blocks]
    target_local_sumexp_ptr,
    target_local_sumexp_stride,
    # [num_logits]
    draft_sampled_ptr,
    # [max_num_reqs, num_speculative_steps, V]
    draft_logits_ptr,
    draft_logits_stride_0,
    draft_logits_stride_1,
    # [num_logits, num_blocks]
    draft_local_max_ptr,
    draft_local_max_stride,
    # [num_logits, num_blocks]
    draft_local_sumexp_ptr,
    draft_local_sumexp_stride,
    # [num_reqs + 1]
    cu_num_logits_ptr,
    # [num_reqs]
    idx_mapping_ptr,
    # [max_num_reqs]
    temp_ptr,
    draft_temp_ptr,
    # [max_num_reqs]
    seed_ptr,
    # [num_logits]
    pos_ptr,
    # [num_speculative_steps]
    synthetic_conditional_rates_ptr,
    # [num_logits]
    cumulative_log_p_ptr,
    # [num_logits, num_blocks]
    local_residual_mass_ptr,
    local_residual_mass_stride,
    # [num_logits, num_blocks], same layout as target_local_sumexp
    entropy_partials_ptr,
    vocab_num_blocks,
    PADDED_VOCAB_NUM_BLOCKS: tl.constexpr,
    HAS_DRAFT_LOGITS: tl.constexpr,
    SYNTHETIC_MODE: tl.constexpr,
    USE_BLOCK_VERIFICATION: tl.constexpr,
    USE_ENTROPY_VERIFY: tl.constexpr,
    POSTERIOR_THRESHOLD: tl.constexpr,
    POSTERIOR_ALPHA: tl.constexpr,
):
    req_idx = tl.program_id(0)
    # Cast to int64 before pointer arithmetic: triton-ascend computes
    # offsets in int32, which overflows when num_logits exceeds INT32_MAX
    # (upstream vllm #46560).
    req_state_idx = tl.load(idx_mapping_ptr + req_idx).to(tl.int64)
    start_idx = tl.load(cu_num_logits_ptr + req_idx).to(tl.int64)
    end_idx = tl.load(cu_num_logits_ptr + req_idx + 1)
    num_tokens = end_idx - start_idx
    seed = tl.load(seed_ptr + req_state_idx)
    temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)

    rejected_step = tl.full((), 0, tl.int64)
    target_lse = 0.0
    draft_lse = 0.0
    accepted = True
    for i in range(num_tokens - 1):
        if accepted:
            logit_idx = start_idx + i
            draft_sampled = tl.load(draft_sampled_ptr + logit_idx + 1)
            if temp == 0.0:
                # Greedy sampling. Accept IFF draft matches target argmax.
                # NOTE: Target argmax is stored directly so that resampling
                # can be skipped upon rejection.
                target_blocks = tl.arange(0, PADDED_VOCAB_NUM_BLOCKS)
                target_blocks_mask = target_blocks < vocab_num_blocks
                target_local_max = tl.load(
                    target_local_max_ptr + logit_idx * target_local_max_stride + target_blocks,
                    mask=target_blocks_mask,
                    other=float("-inf"),
                )
                max_target_block_idx = tl.argmax(target_local_max, axis=0)
                target_argmax = tl.load(
                    target_local_argmax_ptr + logit_idx * target_local_argmax_stride + max_target_block_idx
                )
                if SYNTHETIC_MODE:
                    # Synthetic acceptance: accept IFF u ~ U(0, 1) < rate.
                    # Upstream uses tl_rand32(seed, pos, includes_zero=False);
                    # NPU Triton lacks scalar tl.rand, so reuse the 1-element
                    # block + reduction pattern from the non-greedy path below.
                    u_pos = tl.load(pos_ptr + logit_idx).to(tl.int32)
                    u_seed = tl.randint(seed, u_pos)
                    u = tl.max(tl.rand(u_seed, tl.arange(0, 1)).to(tl.float32), axis=0)
                    u = tl.maximum(u, _TL_RAND_MIN)
                    rate = tl.load(synthetic_conditional_rates_ptr + i)
                    accepted &= u < rate
                    # -1 placeholder draft tokens can never be accepted.
                    accepted &= draft_sampled >= 0
                    # Keep the accepted draft token; store the target argmax
                    # upon rejection so resampling can be skipped.
                    token = tl.where(accepted, draft_sampled.to(tl.int64), target_argmax)
                    tl.store(sampled_ptr + req_idx * sampled_stride + i, token)
                else:
                    accepted &= target_argmax == draft_sampled
                    tl.store(sampled_ptr + req_idx * sampled_stride + i, target_argmax)
            elif USE_BLOCK_VERIFICATION:
                accepted = draft_sampled >= 0
                if accepted:
                    u_pos = tl.load(pos_ptr + logit_idx).to(tl.int32)
                    # An uncommitted position can be verified again at a
                    # different step in the next block.
                    u_seed = tl.randint(spec_step_seed(seed, i), u_pos)
                    u = tl.max(tl.rand(u_seed, tl.arange(0, 1)).to(tl.float32), axis=0)
                    u = tl.maximum(u, _TL_RAND_MIN)
                    prefix_joint_ratio = tl.exp(tl.load(cumulative_log_p_ptr + logit_idx).to(tl.float32))
                    next_draft_token = tl.load(
                        draft_sampled_ptr + logit_idx + 2,
                        mask=i < num_tokens - 2,
                        other=-1,
                    ).to(tl.int64)
                    if next_draft_token >= 0:
                        residual_mass = _compute_global_residual_mass(
                            local_residual_mass_ptr,
                            local_residual_mass_stride,
                            prefix_joint_ratio,
                            target_logits_ptr,
                            target_logits_stride,
                            target_local_max_ptr,
                            target_local_max_stride,
                            target_local_sumexp_ptr,
                            target_local_sumexp_stride,
                            next_draft_token,
                            logit_idx + 1,
                            vocab_num_blocks,
                            PADDED_VOCAB_NUM_BLOCKS,
                            HAS_DRAFT_LOGITS,
                        )
                        denom = residual_mass + 1.0 - prefix_joint_ratio
                        h = tl.where(denom > 0.0, residual_mass / denom, 1.0)
                    else:
                        h = prefix_joint_ratio
                    if USE_ENTROPY_VERIFY:
                        threshold = _compute_entropy_threshold(
                            entropy_partials_ptr,
                            target_local_sumexp_stride,
                            logit_idx,
                            vocab_num_blocks,
                            PADDED_VOCAB_NUM_BLOCKS,
                            POSTERIOR_THRESHOLD,
                            POSTERIOR_ALPHA,
                        )
                        # A zero-mass prefix stays ineligible even if threshold * u underflows.
                        accept_prefix = (h > 0.0) & (threshold * u <= h)
                    else:
                        accept_prefix = u <= h
                    rejected_step = tl.where(accept_prefix, i + 1, rejected_step)
                    tl.store(sampled_ptr + req_idx * sampled_stride + i, draft_sampled)
            else:
                # -1 is used for placeholder draft token ids that should be
                # rejected.
                is_valid_draft = draft_sampled >= 0
                # Avoid possible OOB ptr access.
                draft_sampled = tl.maximum(0, draft_sampled)
                target_logit = tl.load(target_logits_ptr + logit_idx * target_logits_stride + draft_sampled).to(
                    tl.float32
                )
                target_lse = _compute_global_lse(
                    target_local_max_ptr,
                    target_local_max_stride,
                    target_local_sumexp_ptr,
                    target_local_sumexp_stride,
                    logit_idx,
                    vocab_num_blocks,
                    PADDED_VOCAB_NUM_BLOCKS,
                )
                target_log_prob = target_logit - target_lse
                # Draw the acceptance threshold u ~ U(0, 1). Upstream uses
                # tl_rand64/tl_rand32; NPU Triton lacks float64 tl_rand64 and
                # scalar tl.rand, so generate u from a 1-element block and
                # clamp away from 0 so that tl.log(u) stays finite.
                # NPU: cast pos to int32 so philox uses the 32-bit path.
                # uint64 umulhi is not supported by the Ascend vector core.
                # Position values fit in int32 in practice.
                u_pos = tl.load(pos_ptr + logit_idx).to(tl.int32)
                u_seed = tl.randint(seed, u_pos)
                u = tl.max(tl.rand(u_seed, tl.arange(0, 1)).to(tl.float32), axis=0)
                u = tl.maximum(u, _TL_RAND_MIN)
                if HAS_DRAFT_LOGITS:
                    draft_logit = tl.load(
                        draft_logits_ptr
                        + req_state_idx * draft_logits_stride_0
                        + i * draft_logits_stride_1
                        + draft_sampled
                    ).to(tl.float32)
                    # Match the temperature-scaled block statistics.
                    draft_temp = tl.load(draft_temp_ptr + req_state_idx).to(tl.float32)
                    draft_logit = draft_logit / draft_temp
                    draft_lse = _compute_global_lse(
                        draft_local_max_ptr,
                        draft_local_max_stride,
                        draft_local_sumexp_ptr,
                        draft_local_sumexp_stride,
                        logit_idx,
                        vocab_num_blocks,
                        PADDED_VOCAB_NUM_BLOCKS,
                    )
                    draft_log_prob = draft_logit - draft_lse
                else:
                    # One-hot draft: q(draft_token) = 1, log_q = 0.
                    draft_log_prob = 0.0
                if SYNTHETIC_MODE:
                    # Synthetic acceptance: accept IFF u ~ U(0, 1) < rate.
                    # The logprob/LSE values above are still needed to
                    # resample the rejected token.
                    rate = tl.load(synthetic_conditional_rates_ptr + i)
                    accepted &= u < rate
                elif USE_ENTROPY_VERIFY:
                    accepted &= _entropy_verify(
                        entropy_partials_ptr,
                        target_local_sumexp_stride,
                        logit_idx,
                        vocab_num_blocks,
                        target_log_prob,
                        draft_log_prob,
                        u,
                        PADDED_VOCAB_NUM_BLOCKS,
                        POSTERIOR_THRESHOLD,
                        POSTERIOR_ALPHA,
                    )
                else:
                    # Probability ratio test: p(x) > u * q(x)
                    # Equivalent log form: log_p(x) > log(u) + log_q(x)
                    accepted &= target_log_prob > tl.log(u) + draft_log_prob
                # -1 placeholder draft tokens can never be accepted.
                accepted &= is_valid_draft
                tl.store(sampled_ptr + req_idx * sampled_stride + i, draft_sampled)
            if not USE_BLOCK_VERIFICATION or temp == 0.0:
                rejected_step += accepted
    tl.store(rejected_steps_ptr + req_idx, rejected_step)
    if USE_BLOCK_VERIFICATION and (temp != 0.0 and rejected_step < num_tokens - 1):
        rejected_idx = start_idx + rejected_step
        target_lse = _compute_global_lse(
            target_local_max_ptr,
            target_local_max_stride,
            target_local_sumexp_ptr,
            target_local_sumexp_stride,
            rejected_idx,
            vocab_num_blocks,
            PADDED_VOCAB_NUM_BLOCKS,
        )
        if HAS_DRAFT_LOGITS:
            draft_lse = _compute_global_lse(
                draft_local_max_ptr,
                draft_local_max_stride,
                draft_local_sumexp_ptr,
                draft_local_sumexp_stride,
                rejected_idx,
                vocab_num_blocks,
                PADDED_VOCAB_NUM_BLOCKS,
            )
    tl.store(target_rejected_logsumexp_ptr + req_idx, target_lse)
    tl.store(draft_rejected_logsumexp_ptr + req_idx, draft_lse)


@triton.jit
def _r22_local_winners(logits, pairs):
    part = tl.program_id(0)
    row = part // 8
    cols = (part % 8) * 2048 + tl.arange(0, 2048)
    scores = tl.load(logits + row * 16160 + cols, mask=cols < 16160, other=float("-inf")).to(tl.float32)
    best, lane = tl.max(scores, axis=0, return_indices=True)
    tl.store(pairs + part * 2, best)
    # Every local id is exactly representable in fp32.
    tl.store(pairs + part * 2 + 1, ((part % 8) * 2048 + lane).to(tl.float32))


@triton.jit
def _r22_finish_greedy(
    peers,
    input_ids,
    positions,
    logits_indices,
    local_pos,
    idx_mapping,
    prefill_len,
    seq_lens,
    sampled,
    num_sampled,
    num_rejected,
):
    rows = tl.arange(0, 8)
    cols = tl.arange(0, 64)
    # Rank-major, then row, then ascending vocab slice. The first maximum
    # wins across ties, including those on either side of a rank boundary.
    pair = ((cols[None, :] // 8) * 48 + rows[:, None] * 8 + cols[None, :] % 8) * 2
    values = tl.load(peers + pair, mask=rows[:, None] < 6, other=float("-inf"))
    best = tl.argmax(values, axis=1)
    offsets = ((best // 8) * 48 + rows * 8 + best % 8) * 2
    ids = tl.load(peers + offsets + 1, mask=rows < 6, other=0).to(tl.int32) + (best // 8) * 16160
    # Mirror gather_draft_sampled, including a P/D step with placeholders.
    slot = tl.load(idx_mapping)
    prompt = tl.load(prefill_len + slot)
    next_row = tl.load(logits_indices + rows + 1, mask=rows < 5, other=0)
    token = tl.load(input_ids + next_row, mask=rows < 5, other=-1)
    pos = tl.load(positions + next_row, mask=rows < 5, other=0)
    local = tl.load(local_pos + rows + 1, mask=rows < 5, other=0)
    draft = tl.where((local > 0) & (pos - local < prompt), -1, token)
    first = tl.min(tl.where((rows < 5) & (ids != draft), rows, 5), axis=0)
    tl.store(sampled + rows, ids.to(tl.int64), mask=rows <= first)
    prefill = tl.load(seq_lens) < prompt
    tl.store(num_sampled, tl.where(prefill, 0, first + 1))
    tl.store(num_rejected, tl.where(prefill, 0, 5 - first))


@device_program
def _compile_opt65():
    from .._internal import ascendc

    aot = ascendc.program("opt65_ag")
    if aot is not None:
        return aot
    from ..comm.ubmem_dsl import (
        CACHE_NOTALLOC_KEEP,
        PIPE,
        WINDOW_BYTES,
        Buffer,
        MemLoc,
        Tensor,
        _gm_view,
        _sv_check,
        _sv_pack,
        copy_options,
        dsl,
        dtypes,
        from_tensor,
        get_block_idx,
        host,
        kernel,
        make_layout,
        mem_copy,
        scalar,
        vec_sync_notify,
        vec_sync_pipe,
        vec_sync_wait,
    )

    @kernel(schedmode=1)
    def _opt65_exchange(source: Tensor, output: Tensor, inbox: Tensor, rank_id: dtypes.uint64):
        rank = dtypes.int64(rank_id)
        peer = (dtypes.int64(get_block_idx()) + rank) % WORLD_SIZE
        buf = Buffer(MemLoc.UB, dtypes.uint16, make_layout((256,)))
        src = from_tensor(source, dtypes.uint16, make_layout((192,)))
        mem_copy(buf[:192], src)
        # 6 rows, 8 peers, 8 pairs. Interleave ranks on the DMA write.
        dst = from_tensor(output, dtypes.uint16, make_layout((6, 32), stride=(256, 1)), offset=peer * 64)
        if peer == rank:
            mem_copy(dst, from_tensor(buf, dtypes.uint16, make_layout((6, 32))))
        else:
            # Duplicate one aligned stripe for padding. Never transmit stale UB.
            mem_copy(buf[192:256], src[:64])
            cnt = from_tensor(inbox, dtypes.uint64, make_layout((1,)), offset=GREEDY_INBOX_OFFSET + peer * 64).ptr(0)
            seq = scalar.load_bypass(cnt)
            target = scalar.load_bypass(from_tensor(inbox, dtypes.uint64, make_layout((WORLD_SIZE,))).ptr(peer))
            bank = GREEDY_INBOX_OFFSET + 4096 + dtypes.int64(seq & dtypes.uint64(1)) * 8192
            local = bank + peer * 1024
            remote = dtypes.int64(target) + bank + rank * 1024
            tx = Buffer(MemLoc.UB, dtypes.uint16, make_layout((512,)))
            rx = Buffer(MemLoc.UB, dtypes.uint16, make_layout((512,)))
            recv = Buffer(MemLoc.UB, dtypes.uint16, make_layout((256,)))
            status = Buffer(MemLoc.UB, dtypes.uint16, make_layout((16,)))
            gen = dtypes.uint16((seq >> 1) + dtypes.uint64(1))
            _sv_pack(buf, tx, gen, 2)
            mem_copy(
                _gm_view(remote, 256, dtypes.uint32),
                from_tensor(tx, dtypes.uint32, make_layout((256,))),
                options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP),
            )
            pending = dtypes.int32(1)
            while pending != 0:
                mem_copy(
                    from_tensor(rx, dtypes.uint32, make_layout((256,))),
                    from_tensor(inbox, dtypes.uint32, make_layout((256,)), offset=local),
                    options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP),
                )
                _sv_check(rx, recv, status, gen, 2)
                vec_sync_notify(PIPE.V, PIPE.S, 3)
                vec_sync_wait(PIPE.V, PIPE.S, 3)
                scalar.data_barrier(scope="ub")
                pending = dtypes.int32(status[0])
            mem_copy(dst, from_tensor(recv, dtypes.uint16, make_layout((6, 32))))
            scalar.vec_store_bypass(cnt, seq + dtypes.uint64(1))
            scalar.data_barrier(scope="gm")
        vec_sync_pipe(PIPE.MTE3)

    @host
    def _opt65_ag(source: Tensor, output: Tensor, inbox: Tensor, rank: dtypes.uint64):
        _opt65_exchange[WORLD_SIZE](source, output, inbox, rank)

    return dsl.compile(
        _opt65_ag,
        dsl.TensorSpec((192,), dtypes.bfloat16),
        dsl.TensorSpec((1536,), dtypes.bfloat16),
        dsl.TensorSpec((WINDOW_BYTES,), dtypes.uint8),
        dtypes.uint64,
    )


@triton.jit
def _opt65_rows(
    peers,
    input_ids,
    positions,
    logits_indices,
    local_pos,
    idx_mapping,
    prefill_len,
    seq_lens,
    work,
    table,
    cu,
    drafted,
    verified,
):
    row = tl.program_id(0)
    if row < 6:
        # Same 64 FP32 scores in increasing rank, then tile order.
        raw = tl.load(peers + row * 128 + tl.arange(0, 128))
        values, local_ids = tl.split(tl.reshape(raw, (64, 2)))
        best = tl.argmax(values, axis=0)
        ids = tl.where(tl.arange(0, 64) == best, local_ids.to(tl.int32), 0)
        winner = tl.sum(ids, axis=0) + (best // 8) * 16160
        tl.store(work + row, winner)
    elif row == 6:
        slot = tl.load(idx_mapping)
        prompt = tl.load(prefill_len + slot)
        rows = tl.arange(0, 8)
        next_row = tl.load(logits_indices + rows + 1, mask=rows < 5, other=0)
        token = tl.load(input_ids + next_row, mask=rows < 5, other=-1)
        pos = tl.load(positions + next_row, mask=rows < 5, other=0)
        local = tl.load(local_pos + rows + 1, mask=rows < 5, other=0)
        draft = tl.where((local > 0) & (pos - local < prompt), -1, token)
        tl.store(work + 16 + rows, draft)
        tl.store(work + 24, (tl.load(seq_lens) < prompt).to(tl.int32))
    else:
        req = tl.load(idx_mapping).to(tl.int64)
        col = tl.arange(0, 8)
        tokens = tl.load(table + req * 5 + col, mask=col < 5, other=-1)
        count = tl.sum((tokens != -1).to(tl.int32), axis=0).to(tl.int64)
        available = (tl.load(cu + 1) - tl.load(cu) - 1).to(tl.int64)
        tl.store(drafted, count)
        tl.store(verified, tl.minimum(count, available))


@triton.jit
def _opt65_finish(work, sampled, num_sampled, num_rejected):
    rows = tl.arange(0, 8)
    ids = tl.load(work + rows, mask=rows < 6, other=0)
    draft = tl.load(work + 16 + rows)
    first = tl.min(tl.where((rows < 5) & (ids != draft), rows, 5), axis=0)
    tl.store(sampled + rows, ids.to(tl.int64), mask=rows <= first)
    prefill = tl.load(work + 24) != 0
    tl.store(num_sampled, tl.where(prefill, 0, first + 1))
    tl.store(num_rejected, tl.where(prefill, 0, 5 - first))


def run_rejection_prefix(
    target_logits: torch.Tensor,
    target_argmax: torch.Tensor,
    target_max: torch.Tensor,
    target_sumexp: torch.Tensor,
    draft_sampled: torch.Tensor,
    cu_num_logits: torch.Tensor,
    positions: torch.Tensor,
    idx_mapping: torch.Tensor,
    temperature: torch.Tensor,
    seeds: torch.Tensor,
    *,
    steps: int,
    draft_logits: torch.Tensor | None = None,
    draft_max: torch.Tensor | None = None,
    draft_sumexp: torch.Tensor | None = None,
    draft_temperature: torch.Tensor | None = None,
    synthetic_rates: torch.Tensor | None = None,
    cumulative_log_p: torch.Tensor | None = None,
    residual_mass: torch.Tensor | None = None,
    entropy_partials: torch.Tensor | None = None,
    posterior_threshold: float | None = None,
    posterior_alpha: float = 0.4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Verify draft prefixes with caller-computed vocabulary block statistics.

    Target logits have shape [rows, vocab], maxima and sums [rows, blocks]
    are FP32 and block argmax IDs are int64. Supply unsharded draft logits
    [requests, steps, vocab] and their two statistics together, or omit all
    three for one-hot drafts. Each request spans at most steps+1 rows.
    Cumulative log probabilities select block verification. A posterior
    threshold enables entropy verification. All scratch is local to the call.

    Returns int64 candidate rows, int32 accepted prefix lengths, and two
    FP32 log normalizers for the host's rejection or bonus resampling step.
    Only accepted IDs and a greedy mismatch are defined before resampling.
    """
    rows, vocab = target_logits.shape
    requests = idx_mapping.numel()
    capacity = temperature.numel()
    if min(rows, vocab, requests, capacity, steps) <= 0 or not requests <= rows <= requests * (steps + 1):
        raise ValueError("Invalid request or vocabulary geometry")
    if target_max.ndim != 2 or not target_max.shape[1]:
        raise ValueError("Expected a nonempty block axis")
    blocks = target_max.shape[1]
    has_draft = draft_logits is not None
    block = cumulative_log_p is not None
    entropy = posterior_threshold is not None
    if (draft_max is not None) != has_draft or (draft_sumexp is not None) != has_draft:
        raise ValueError("Provide both draft statistics with the draft cache")
    if block and synthetic_rates is not None:
        raise ValueError("Block verification cannot use synthetic acceptance")
    if block and has_draft and residual_mass is None:
        raise ValueError("Block verification of dense drafts needs residual mass")
    if entropy and (synthetic_rates is not None or not 0 < posterior_threshold <= 1 or not posterior_alpha >= 0):
        raise ValueError("Invalid entropy verification parameters")
    if entropy and posterior_alpha > 0 and entropy_partials is None:
        raise ValueError("Missing per-block entropy contributions")
    if draft_temperature is None:
        draft_temperature = temperature
    check_device(
        target_logits,
        target_argmax,
        target_max,
        target_sumexp,
        draft_sampled,
        cu_num_logits,
        positions,
        idx_mapping,
        temperature,
        seeds,
        draft_logits,
        draft_max,
        draft_sumexp,
        draft_temperature,
        synthetic_rates,
        cumulative_log_p,
        residual_mass,
        entropy_partials,
    )
    check_tensor(target_logits)
    check_tensor(target_argmax, (rows, blocks), torch.int64)
    for stat in (target_max, target_sumexp, draft_max, draft_sumexp, residual_mass, entropy_partials):
        if stat is not None:
            check_tensor(stat, (rows, blocks), torch.float32)
    for tensor, length in (
        (cu_num_logits, requests + 1),
        (positions, rows),
        (draft_sampled, rows),
        (idx_mapping, requests),
        (seeds, capacity),
    ):
        check_tensor(tensor, (length,))
        if tensor.dtype not in (torch.int32, torch.int64):
            raise TypeError("Expected int32 or int64 request metadata")
    for t in (temperature, draft_temperature):
        check_tensor(t, (capacity,), torch.float32)
    if synthetic_rates is not None:
        check_tensor(synthetic_rates, (steps,), torch.float32)
    if cumulative_log_p is not None:
        check_tensor(cumulative_log_p, (rows,), torch.float32)
    if draft_logits is not None:
        check_tensor(draft_logits, (capacity, steps, vocab), contiguous=False)
        if draft_logits.stride(-1) != 1:
            raise ValueError("Draft vocabulary stride must be one")
    sampled = target_logits.new_empty((requests, steps + 1), dtype=torch.int64)
    accepted = target_logits.new_empty(requests, dtype=torch.int32)
    target_lse = target_logits.new_empty(requests, dtype=torch.float32)
    draft_lse = torch.empty_like(target_lse)
    _probabilistic_rejection_kernel[(requests,)](
        sampled,
        sampled.stride(0),
        accepted,
        target_lse,
        draft_lse,
        target_logits,
        target_logits.stride(0),
        target_argmax,
        blocks,
        target_max,
        blocks,
        target_sumexp,
        blocks,
        draft_sampled,
        draft_logits,
        draft_logits.stride(0) if has_draft else 0,
        draft_logits.stride(1) if has_draft else 0,
        draft_max,
        blocks,
        draft_sumexp,
        blocks,
        cu_num_logits,
        idx_mapping,
        temperature,
        draft_temperature,
        seeds,
        positions,
        synthetic_rates,
        cumulative_log_p,
        residual_mass,
        blocks,
        entropy_partials,
        blocks,
        PADDED_VOCAB_NUM_BLOCKS=triton.next_power_of_2(blocks),
        HAS_DRAFT_LOGITS=has_draft,
        SYNTHETIC_MODE=synthetic_rates is not None,
        USE_BLOCK_VERIFICATION=block,
        USE_ENTROPY_VERIFY=entropy,
        POSTERIOR_THRESHOLD=posterior_threshold if entropy else 1.0,
        POSTERIOR_ALPHA=posterior_alpha if entropy else 0.0,
        num_warps=1,
    )
    return sampled, accepted, target_lse, draft_lse


def local_winners(shard: torch.Tensor) -> torch.Tensor:
    """Reduce contiguous BF16 logits [6,16160] to 48 interleaved FP32 (score, ID) pairs."""
    check_device(shard)
    check_tensor(shard, (6, 16160), torch.bfloat16)
    pairs = shard.new_empty((1, 96), dtype=torch.float32)
    _r22_local_winners[(48,)](shard, pairs, has_auto_blockify_blacklist_op=True)
    return pairs


def greedy_sample(
    ubmem_ctx: UbMemWindowContext,
    pairs: torch.Tensor,
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    logits_indices: torch.Tensor,
    local_pos: torch.Tensor,
    idx_mapping: torch.Tensor,
    prefill: torch.Tensor,
    seq_lens: torch.Tensor,
    table: torch.Tensor | None,
    cu: torch.Tensor | None,
    *,
    tagged: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Select TP8 winners in rank and tile order. Count actual draft IDs including holes."""
    check_tensor(pairs, (1, 96), torch.float32)
    check_device(pairs, input_ids, positions, logits_indices, local_pos, idx_mapping, prefill, seq_lens, table, cu)
    sampled = pairs.new_empty((1, 6), dtype=torch.int64)
    count = pairs.new_empty((1,), dtype=torch.int32)
    rejected = torch.empty_like(count)
    inputs = (input_ids, positions, logits_indices, local_pos, idx_mapping, prefill, seq_lens)
    if tagged and table is not None and cu is not None:
        inbox = ubmem_ctx.private_window()
        program = _compile_opt65()
        peers = pairs.new_empty((6, 64, 2))
        ubmem_ctx.prepare_launch(pairs, aiv=WORLD_SIZE)
        program(pairs.view(torch.bfloat16).view(-1), peers.view(torch.bfloat16).view(-1), inbox, ubmem_ctx.rank)
        drafted = pairs.new_empty((1,), dtype=torch.int64)
        verified = torch.empty_like(drafted)
        work = pairs.new_empty(32, dtype=torch.int32)
        _opt65_rows[(8,)](peers, *inputs, work, table, cu, drafted, verified, num_warps=1)
        _opt65_finish[(1,)](work, sampled, count, rejected, num_warps=1)
        return sampled, count, rejected, drafted, verified
    peers = ubmem_ctx.all_gather_dim(pairs, dim=0)
    _r22_finish_greedy[(1,)](peers, *inputs, sampled, count, rejected, num_warps=1)
    if table is not None and cu is not None:
        from .dspark_glue import draft_counts

        counts = draft_counts(table, idx_mapping, cu)
        if counts is None:
            raise ValueError("Unsupported draft count metadata")
        return sampled, count, rejected, *counts
    return sampled, count, rejected, None, None
