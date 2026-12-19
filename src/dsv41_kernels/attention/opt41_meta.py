# SPDX-License-Identifier: Apache-2.0
"""Fused attention metadata and Engram history publication."""

import torch
import triton
import triton.language as tl


@triton.jit
def _opt41_fused_attn_meta_kernel(
    active_seq_lens_ptr,
    seq_lens_dst_ptr,
    c2_len0_ptr,
    c2_len1_ptr,
    qsl_ptr,
    pos_ptr,
    c2_bt_ptr,
    c2_full_cos_ptr,
    c2_full_sin_ptr,
    c2_ring_meta_ptr,
    c2_complete_ptr,
    c2_src_pos_ptr,
    c2_out_cos_ptr,
    c2_out_sin_ptr,
    rope_c0_ptr,
    rope_s0_ptr,
    rope_c1_ptr,
    rope_s1_ptr,
    rope_oc0_ptr,
    rope_os0_ptr,
    rope_oc1_ptr,
    rope_os1_ptr,
    win_idx_ptr,
    win_len_ptr,
    packed_desc_ptr,
    lookback_ptr,
    idx_mapping_ptr,
    computed_ptr,
    history_ptr,
    history_stride,
    graph_query_ptr,
    valid_count_ptr,
    NREQ: tl.constexpr,
    DEPTH: tl.constexpr,
    BLOCK_DEPTH: tl.constexpr,
    HAS_GRAPH: tl.constexpr,
    qsl_stride,
    pos_stride,
    c2_src_row_stride,
    c2_src_dim_stride,
    c2_ring_row_stride,
    c2_complete_stride,
    c2_src_pos_stride,
    c2_out_row_stride,
    c2_out_dim_stride,
    T: tl.constexpr,
    HAS_C2_LENS: tl.constexpr,
    HAS_C2_RING: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    ROPE_N: tl.constexpr,
    HAS_SWA_WIN: tl.constexpr,
    WINDOW_SIZE: tl.constexpr,
    WIN_BLOCK: tl.constexpr,
    SLOTS_ARE_INT32: tl.constexpr,
):
    pid = tl.program_id(0)

    if pid == 0:
        seq_len = tl.load(active_seq_lens_ptr).to(tl.int32)
        tl.store(seq_lens_dst_ptr, seq_len)
        if HAS_C2_LENS:
            q = tl.where(seq_len >= 0, seq_len // 2, (seq_len - 1) // 2)
            r = seq_len - q * 2
            tl.store(c2_len0_ptr, q)
            tl.store(c2_len1_ptr, r)
        if HAS_C2_RING:
            start0 = tl.load(qsl_ptr).to(tl.int32)
            end0 = tl.load(qsl_ptr + qsl_stride).to(tl.int32)
            qlen0 = end0 - start0
            used0 = tl.maximum(tl.minimum(end0, T) - start0, 0)
            fb0 = tl.load(c2_bt_ptr).to(tl.int32)
            used0 = tl.where(fb0 > 0, used0, 0)
            ring0 = tl.maximum(seq_len - qlen0, 0)
            ring4 = tl.where(used0 > 0, fb0, 0)
            ring_ix = tl.arange(0, 8)
            ring_ctrl = tl.where(
                ring_ix == 0,
                ring0,
                tl.where(ring_ix == 1, used0, tl.where(ring_ix < 4, start0, ring4)),
            )
            tl.store(c2_ring_meta_ptr + ring_ix * c2_ring_row_stride, ring_ctrl, mask=ring_ix < 5)

    elif pid <= T:
        tok = pid - 1
        p = tl.load(pos_ptr + tok * pos_stride).to(tl.int64)
        pos32 = p.to(tl.int32)
        if HAS_C2_RING:
            qend = tl.load(qsl_ptr + qsl_stride).to(tl.int32)
            first_block = tl.load(c2_bt_ptr).to(tl.int32)
            complete = (tok < qend) & ((pos32 % 2) == 1) & (first_block > 0)
            previous = tl.where(complete, pos32 - 1, 0)
            tl.store(c2_complete_ptr + tok * c2_complete_stride, complete)
            tl.store(c2_src_pos_ptr + tok * c2_src_pos_stride, previous)
            dim = tl.arange(0, 64)
            src_off = previous * c2_src_row_stride + dim * c2_src_dim_stride
            dst_off = tok * c2_out_row_stride + dim * c2_out_dim_stride
            tl.store(c2_out_cos_ptr + dst_off, tl.load(c2_full_cos_ptr + src_off))
            tl.store(c2_out_sin_ptr + dst_off, tl.load(c2_full_sin_ptr + src_off))
        if HAS_SWA_WIN:
            cols = tl.arange(0, WIN_BLOCK)
            length = tl.minimum(pos32 + 1, WINDOW_SIZE)
            start = pos32 + 1 - length
            indices = tl.where(cols < length, start + cols, -1)
            tl.store(win_idx_ptr + tok * WINDOW_SIZE + cols, indices, mask=cols < WINDOW_SIZE)
            tl.store(win_len_ptr + tok, length)
        if HAS_ROPE:
            rope_valid = (p >= 0) & (p < ROPE_N)
            offset = tl.arange(0, 64)
            src = tl.where(rope_valid, p, 0).to(tl.int32) * 64 + offset
            dst = tok * 64 + offset
            tl.store(rope_oc0_ptr + dst, tl.load(rope_c0_ptr + src))
            tl.store(rope_os0_ptr + dst, tl.load(rope_s0_ptr + src))
            tl.store(rope_oc1_ptr + dst, tl.load(rope_c1_ptr + src))
            tl.store(rope_os1_ptr + dst, tl.load(rope_s1_ptr + src))
    elif pid < (1 + T + NREQ):
        if NREQ > 0:
            row = pid - (1 + T)
            # Metadata is [1,6], but all inactive Engram rows must be cleared.
            if HAS_GRAPH:
                query = tl.load(qsl_ptr + tl.minimum(row, 1) * qsl_stride)
                tl.store(graph_query_ptr + row, tl.where(row <= 1, query, T))
                if row == 0:
                    end = tl.load(qsl_ptr + qsl_stride)
                    tl.store(graph_query_ptr + NREQ, tl.where(NREQ == 1, end, T))
                    tl.store(valid_count_ptr, T)
            request = tl.load(idx_mapping_ptr)
            safe_request = tl.maximum(request, 0)
            n = tl.load(computed_ptr + safe_request)
            lanes = tl.arange(0, BLOCK_DEPTH)
            at = n - 1 - lanes
            read_history = (row == 0) & (request >= 0) & (lanes < DEPTH) & (at >= 0)
            history_off = safe_request * history_stride + tl.maximum(at, 0)
            ids = tl.load(history_ptr + history_off, mask=read_history, other=-1)
            tl.store(lookback_ptr + row * DEPTH + lanes, ids, mask=lanes < DEPTH)
    else:
        g = pid - (1 + T + NREQ)
        desc = packed_desc_ptr + g * 4
        slots_addr = tl.load(desc + 0)
        coords_addr = tl.load(desc + 1)
        flat_addr = tl.load(desc + 2)
        control = tl.load(desc + 3).to(tl.int32)
        slot_stride = control >> 3
        skip_update = (control & 4) != 0
        is_r2 = (control & 2) != 0
        half_page = (control & 1) != 0

        if SLOTS_ARE_INT32:
            slots_ptr = slots_addr.to(tl.pointer_type(tl.int32))
        else:
            slots_ptr = slots_addr.to(tl.pointer_type(tl.int64))
        coords_ptr = coords_addr.to(tl.pointer_type(tl.int32))
        flat_ptr = flat_addr.to(tl.pointer_type(tl.int64))

        tokens = tl.arange(0, 8)
        mask = tokens < T
        slots = tl.load(slots_ptr + tokens * slot_stride, mask=mask, other=-1)
        req_end = tl.load(qsl_ptr + qsl_stride).to(tl.int32)
        valid = mask & (tokens < req_end) & (slots >= 0)
        pos_v = tl.load(pos_ptr + tokens * pos_stride, mask=mask, other=0).to(tl.int32)
        complete_slot = ((slots & 1) == 1) & ((pos_v % 2) == 1) & (skip_update == 0)
        valid = tl.where(is_r2, valid & complete_slot, valid)
        physical = tl.where(is_r2, slots >> 1, slots)
        flat_slots = tl.where(valid, physical, -1)
        pages = tl.where(valid, tl.where(half_page, physical >> 6, physical >> 7), -1).to(tl.int32)
        rows = tl.where(valid, tl.where(half_page, physical & 63, physical & 127), -1).to(tl.int32)
        tl.store(flat_ptr + tokens, flat_slots, mask=mask)
        tl.store(coords_ptr + tokens * 2, pages, mask=mask)
        tl.store(coords_ptr + tokens * 2 + 1, rows, mask=mask)


def run_opt41_attn_meta(
    *kernel_args: torch.Tensor | int | bool | None,
    num_tokens: int,
    num_history_requests: int,
    num_packed_rows: int,
    **specialization: int | bool,
) -> None:
    """Launch for six target rows plus the history and packed-slot programs.

    The caller owns descriptor construction and the lifetime of every
    tensor referenced by a packed-slot descriptor during replay.
    """
    if num_tokens != 6 or not 0 <= num_history_requests <= 256 or num_packed_rows < 0:
        raise ValueError("Invalid fused target metadata geometry")
    _opt41_fused_attn_meta_kernel[(1 + num_tokens + num_history_requests + num_packed_rows,)](
        *kernel_args,
        T=num_tokens,
        **specialization,
    )
