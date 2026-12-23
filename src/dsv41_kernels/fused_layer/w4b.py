# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""FP4 TP8 Push-40 AllReduce and optional R19 residual mixing.

Forty vector cores publish 128 columns each through the shared UbMem
epoch protocol. Mode -1 returns the reduction. Mode 0 also produces BF16
mHC output, and mode 2 additionally publishes MXFP8 with column-major scales.
"""

from functools import cache

from .._internal import sync_contract
from .._internal.core_grid import PUSH40_LANES, TRACK_F_GRID, CoreGrid
from ..comm.config import (
    ARRIVE_OFFSET,
    BF16_BYTES,
    CACHE_LINE_BYTES,
    DATA_OFFSET,
    DONE_OFFSET,
    EPOCH_OFFSET,
    FLAG_ROW_BYTES,
    NUM_SLOTS,
    PEER_TABLE_OFFSET,
    SLOT_BYTES,
    WINDOW_BYTES,
    WORLD_SIZE,
)
from .spec import FusedLayerSpec

T = 6
SUPPORTED_TOKENS = (5, 6)
H_DIM = 5120
TOPK = 6
R_DIM = 4
K_MHC = R_DIM * H_DIM
OUT_C = 24
ITERS_MHC = 20

P40_AIVS = PUSH40_LANES
P40_W = H_DIM // P40_AIVS  # 128 = 64 + 64 (exact full-mask vectors!)
P40_ELEMS = T * P40_W  # 768 BF16 = 1536 B
P40_BYTES = P40_ELEMS * BF16_BYTES
REGION_BYTES = T * H_DIM * BF16_BYTES

FP32_LANES = 64
LINE_WORDS = CACHE_LINE_BYTES // 8
ROW_WORDS = WORLD_SIZE * LINE_WORDS
FP4_CTRL_CLEAR_MASK = (1 << 56) | (1 << 48)
CACHE_WRITE = 0
CACHE_NOTALLOC_KEEP = 4

PART_STRIDE = 32
PART_FLOATS = T * P40_AIVS * PART_STRIDE  # 6 * 40 * 32 = 7680
RMS_OFF_FLOATS = PART_FLOATS
RMS_FLOATS = P40_AIVS * 8  # 320
SCRATCH_FLOATS = RMS_OFF_FLOATS + RMS_FLOATS  # 8000 floats = 32 KB
GEMM_SF_COL_STRIDE = T  # compact stride=6 for QKV input and mHC output
GEMM_SF_UB_STRIDE = 32  # local UB vector store padding
GEMM_SF_MIN_BYTES = (H_DIM // 64) * GEMM_SF_COL_STRIDE * 2  # 960 B


@cache
def build_w4b_stage(spec: FusedLayerSpec, *, boundary_moe: bool = False, grid: CoreGrid = TRACK_F_GRID):
    """Return FP4 Push-40 plus the R19 MegaMHC epilogue for the frozen wire layout."""
    mhc_mode = -1 if boundary_moe else spec.w4b_mhc_mode
    push_lanes = grid.w4b_push_lanes
    epoch_lane = grid.w4b_epoch_lane
    sink_start = grid.w4b_sink_start
    peer_start = grid.w4b_peer_start
    t_dim = spec.num_tokens
    gsf_col_stride = spec.w4b_gsf_stride
    p40_elems = t_dim * P40_W
    p40_bytes = p40_elems * BF16_BYTES
    region_bytes = t_dim * H_DIM * BF16_BYTES
    rms_off_floats = t_dim * P40_AIVS * PART_STRIDE
    poll_pause_cycles = spec.poll_pause_cycles
    has_mhc = mhc_mode >= 0
    if spec.w4b_zb_ll:
        raise ValueError("The delivery W4B implementation uses the Push-40 barrier path")

    import cannbotdsl as d
    from cannbotdsl import (
        PIPE,
        Buffer,
        Constexpr,
        MemLoc,
        copy_options,
        get_block_idx,
        get_ctrl,
        get_subblock_id,
        get_system_cycle,
        is_aiv,
        jit,
        mem_copy,
        scalar,
        set_ctrl,
    )
    from cannbotdsl import (
        dtypes as dt,
    )
    from cannbotdsl import range as dsl_range
    from cannbotdsl.lang import vf
    from cannbotdsl.lang.constexpr import range_constexpr
    from cannbotdsl.ops import reg
    from cannbotdsl.ops.reg.cast import RoundingMode
    from cannbotdsl.ops.sync import BlockSync, vec_pipe_barrier, vec_sync_notify, vec_sync_wait
    from cannbotdsl.tensor import from_tensor, make_layout, make_pointer, make_tensor

    @jit
    def _gm_view(address, count: Constexpr[int], dtype: Constexpr):
        return make_tensor(make_pointer(dtype, address, MemLoc.GM), make_layout((count,)))

    @jit
    def _counter(window):
        return from_tensor(window, dt.uint64, make_layout((1,)), offset=EPOCH_OFFSET)

    @jit
    def _peer_table(window):
        return from_tensor(window, dt.uint32, make_layout((2 * WORLD_SIZE,)), offset=PEER_TABLE_OFFSET)

    @jit
    def _publish(peers, rank, offset, value):
        for step in range_constexpr(1, WORLD_SIZE):
            peer = (rank + step) % WORLD_SIZE
            dst = dt.int64(peers[peer]) + offset + rank * CACHE_LINE_BYTES
            scalar.vec_store_bypass(_gm_view(dst, 1, dt.uint64).ptr(0), value)
        scalar.data_barrier(scope="gm")

    @jit
    def _wait_for_peers(window, rank, arrive_offset, next_slot, epoch, ub_slab):
        arrive = from_tensor(window, dt.uint32, make_layout((2 * ROW_WORDS,)), offset=arrive_offset)
        done = from_tensor(
            window, dt.uint32, make_layout((2 * ROW_WORDS,)), offset=DONE_OFFSET + next_slot * FLAG_ROW_BYTES
        )
        arrivals = from_tensor(ub_slab, dt.uint64, make_layout((ROW_WORDS,)), offset=64)
        releases = from_tensor(ub_slab, dt.uint64, make_layout((ROW_WORDS,)), offset=576)
        arrive_dma = from_tensor(arrivals, dt.uint32, make_layout((2 * ROW_WORDS,)))
        done_dma = from_tensor(releases, dt.uint32, make_layout((2 * ROW_WORDS,)))
        previous = dt.uint64(0)
        if epoch >= dt.uint64(NUM_SLOTS):
            previous = epoch - dt.uint64(NUM_SLOTS - 1)
        ready = dt.int32(0)
        while ready == 0:
            vec_pipe_barrier(PIPE.ALL)
            mem_copy(arrive_dma, arrive, options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP))
            mem_copy(done_dma, done, options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP))
            vec_pipe_barrier(PIPE.ALL)
            ready = dt.int32(1)
            for peer in range_constexpr(WORLD_SIZE):
                if rank != peer:
                    if arrivals[peer * LINE_WORDS] < epoch or releases[peer * LINE_WORDS] < previous:
                        ready = dt.int32(0)
            if ready == 0:
                until = get_system_cycle() + poll_pause_cycles
                while get_system_cycle() < until:
                    pass
        vec_pipe_barrier(PIPE.ALL)

    @jit
    def _r19_residual_inputs(
        res_ub, comb_ub, post_ub, pre_ub, gamma_ub, res_gm, comb_gm, post_gm, pre_gm, gamma_gm, c_off
    ):
        mem_copy(res_ub, res_gm.reshape(t_dim * R_DIM, H_DIM)[0 : t_dim * R_DIM, c_off : c_off + P40_W])
        mem_copy(comb_ub, from_tensor(comb_gm, dt.float32, make_layout((t_dim * 16,))))
        mem_copy(post_ub[0 : t_dim * R_DIM], from_tensor(post_gm, dt.float32, make_layout((t_dim * R_DIM,))))
        mem_copy(pre_ub[0 : t_dim * R_DIM], from_tensor(pre_gm, dt.float32, make_layout((t_dim * R_DIM,))))
        mem_copy(gamma_ub, gamma_gm[c_off : c_off + P40_W])

    @jit
    def _r19_exchange(window, peers, rank, peer, slot, epoch):
        # One control AIV per remote rank. The payload fence has retired on
        # all 40 writers. FP4 polls ARRIVE with the scalar bypass.
        arrive = ARRIVE_OFFSET + slot * FLAG_ROW_BYTES
        vec_pipe_barrier(PIPE.ALL)
        address = dt.int64(peers[peer]) + arrive + rank * CACHE_LINE_BYTES
        scalar.vec_store_bypass(_gm_view(address, 1, dt.uint64).ptr(0), epoch)
        scalar.data_barrier(scope="gm")

        line = peer * CACHE_LINE_BYTES
        arr_p = from_tensor(window, dt.uint64, make_layout((1,)), offset=arrive + line).ptr(0)
        ready = dt.int32(0)
        while ready == 0:
            if scalar.load_bypass(arr_p) >= epoch:
                ready = dt.int32(1)
            else:
                until = get_system_cycle() + poll_pause_cycles
                while get_system_cycle() < until:
                    pass
        vec_pipe_barrier(PIPE.ALL)

    @jit
    def _sum_p40_rows(rows, result):
        with vf(mode="simd"):
            mask = reg.full_mask()
            for col in dsl_range(0, p40_elems, FP32_LANES, unroll=4):
                total = reg.vcast(
                    reg.vload_unpack(rows, col, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=mask
                )
                for peer in range_constexpr(1, WORLD_SIZE):
                    part = reg.vload_unpack(rows, peer * p40_elems + col, unpack_mode=reg.UnpackMode.B16_TO_B32)
                    total = reg.vadd(total, reg.vcast(part, dt.float32, mask=mask), mask=mask)
                reg.vstore_pack(
                    result,
                    col,
                    reg.vcast(total, dt.bfloat16, mask=mask, rounding=RoundingMode.RN),
                    mask,
                    pack_mode=reg.PackMode.B32_TO_B16,
                )
            reg.vmem_bar(mode="vst_vld")

    @jit
    def _combine_push40_mhc_epilogue(
        routes_gm,
        shared_gm,
        out_gm,
        prob_gm,
        multiplier,
        window,
        rank_id,
        res_gm,
        pre_gm,
        post_gm,
        comb_gm,
        fn_gm,
        scale_gm,
        base_gm,
        gamma_gm,
        mhc_scratch_gm,
        new_res_gm,
        new_pre_gm,
        new_post_gm,
        new_comb_gm,
        y_bf16_gm,
        y_fp8_gm,
        y_sf_gm,
        norm_eps,
        hc_eps,
        mhc_mode: Constexpr[int],
    ):
        """40-AIV combine + Push-40 UbMem AR + optional tail-UB MegaMHC (mode -1 / 0 / 2).

        R19 defers the DOWN fence until immediately before its first consumer.
        """
        if is_aiv():
            aiv = dt.int64(get_block_idx()) * 2 + dt.int64(get_subblock_id())
            rank = dt.int64(rank_id)
            saved = get_ctrl()
            set_ctrl(saved & ~FP4_CTRL_CLEAR_MASK)

            s_ar_a = BlockSync("all_vec_to_vec", flag_id=sync_contract.W4B_AR_A)
            s_ar_b = BlockSync("all_vec_to_vec", flag_id=sync_contract.W4B_AR_B)
            s_ar_c = BlockSync("all_vec_to_vec", flag_id=sync_contract.W4B_AR_C)

            epoch = scalar.load_bypass(_counter(window).ptr(0))
            slot = dt.int64(epoch) & (NUM_SLOTS - 1)
            ub_slab = Buffer(MemLoc.UB, dt.uint8, make_layout((90112,)))
            peers = from_tensor(ub_slab, dt.uint64, make_layout((WORLD_SIZE,)), offset=0)
            buf = from_tensor(ub_slab, dt.bfloat16, make_layout((p40_elems,)), offset=64)
            rows = from_tensor(ub_slab, dt.bfloat16, make_layout((WORLD_SIZE * p40_elems,)), offset=1600)
            sc_ub = from_tensor(ub_slab, dt.float32, make_layout((8,)), offset=64)
            bs_ub = from_tensor(ub_slab, dt.float32, make_layout((32,)), offset=128)

            # These slices are disjoint from the live route and shared data.
            gamma_ub = from_tensor(ub_slab, dt.bfloat16, make_layout((P40_W,)), offset=29248)
            post_ub = from_tensor(ub_slab, dt.float32, make_layout((32,)), offset=29504)
            pre_ub = from_tensor(ub_slab, dt.float32, make_layout((32,)), offset=29632)
            res_ub = from_tensor(ub_slab, dt.bfloat16, make_layout((t_dim * R_DIM, P40_W)), offset=78912)
            comb_ub = from_tensor(ub_slab, dt.float32, make_layout((t_dim * 16,)), offset=85056)
            if d.const_expr(has_mhc):
                if aiv <= epoch_lane or (aiv >= peer_start and aiv < peer_start + WORLD_SIZE - 1):
                    mem_copy(from_tensor(peers, dt.uint32, make_layout((2 * WORLD_SIZE,))), _peer_table(window))
                if aiv < push_lanes:
                    c_off = aiv * P40_W
                    _r19_residual_inputs(
                        res_ub,
                        comb_ub,
                        post_ub,
                        pre_ub,
                        gamma_ub,
                        res_gm,
                        comb_gm,
                        post_gm,
                        pre_gm,
                        gamma_gm,
                        c_off,
                    )

            if d.const_expr(not has_mhc):
                if aiv <= P40_AIVS:
                    mem_copy(from_tensor(peers, dt.uint32, make_layout((2 * WORLD_SIZE,))), _peer_table(window))

            # Step A: combine the completed DOWN outputs and push 40 stripes.
            if aiv < P40_AIVS:
                c_off = aiv * P40_W
                slice_off = aiv * p40_bytes
                s_ub = from_tensor(ub_slab, dt.bfloat16, make_layout((t_dim, P40_W)), offset=23104)
                if aiv < push_lanes:
                    loc_off = DATA_OFFSET + slot * SLOT_BYTES + rank * region_bytes + slice_off
                    mem_copy(
                        from_tensor(rows, dt.bfloat16, make_layout((p40_elems,)), offset=rank * p40_bytes),
                        from_tensor(window, dt.bfloat16, make_layout((p40_elems,)), offset=loc_off),
                    )
                else:
                    p24_ub = from_tensor(ub_slab, dt.bfloat16, make_layout((4 * t_dim, P40_W)), offset=13888)
                    mem_copy(p24_ub, routes_gm[0 : 4 * t_dim, c_off : c_off + P40_W])
                    mem_copy(s_ub, shared_gm[0:t_dim, c_off : c_off + P40_W])
                    vec_pipe_barrier(PIPE.ALL)
                    p24_f = p24_ub.reshape(4 * t_dim * P40_W)
                    s_f = s_ub.reshape(t_dim * P40_W)
                    with vf(mode="simd"):
                        fm = reg.full_mask()
                        for tk_i in dsl_range(t_dim, unroll=t_dim):
                            t_s = tk_i * P40_W
                            a_lo = reg.vcast(
                                reg.vload_unpack(s_f, t_s + 0, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                dt.float32,
                                mask=fm,
                            )
                            a_hi = reg.vcast(
                                reg.vload_unpack(s_f, t_s + 64, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                dt.float32,
                                mask=fm,
                            )
                            for cp in dsl_range(4, unroll=4):
                                po = (cp * t_dim + tk_i) * P40_W
                                a_lo = reg.vadd(
                                    a_lo,
                                    reg.vcast(
                                        reg.vload_unpack(p24_f, po + 0, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                        dt.float32,
                                        mask=fm,
                                    ),
                                    mask=fm,
                                )
                                a_hi = reg.vadd(
                                    a_hi,
                                    reg.vcast(
                                        reg.vload_unpack(p24_f, po + 64, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                        dt.float32,
                                        mask=fm,
                                    ),
                                    mask=fm,
                                )
                            reg.vstore_pack(
                                buf,
                                t_s + 0,
                                reg.vcast(a_lo, dt.bfloat16, mask=fm, rounding=RoundingMode.RN),
                                fm,
                                pack_mode=reg.PackMode.B32_TO_B16,
                            )
                            reg.vstore_pack(
                                buf,
                                t_s + 64,
                                reg.vcast(a_hi, dt.bfloat16, mask=fm, rounding=RoundingMode.RN),
                                fm,
                                pack_mode=reg.PackMode.B32_TO_B16,
                            )
                        reg.vmem_bar(mode="vst_vld")
                    vec_pipe_barrier(PIPE.ALL)
                    for step in range_constexpr(1, WORLD_SIZE):
                        peer = rank ^ step
                        dst_addr = (
                            dt.int64(peers[peer]) + DATA_OFFSET + slot * SLOT_BYTES + rank * region_bytes + slice_off
                        )
                        mem_copy(
                            _gm_view(dst_addr, p40_elems, dt.bfloat16),
                            buf,
                            options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP),
                        )
                vec_pipe_barrier(PIPE.MTE3)
            elif aiv == epoch_lane:
                vec_pipe_barrier(PIPE.ALL)
            elif d.const_expr(mhc_mode >= 0):
                if aiv >= sink_start and aiv < peer_start:
                    mem_copy(sc_ub[0:3], scale_gm[0:3])
                    mem_copy(bs_ub[0:OUT_C], base_gm[0:OUT_C])
                    vec_pipe_barrier(PIPE.ALL)

            s_ar_a.arrive(PIPE.MTE3)
            if d.const_expr(has_mhc):
                if aiv >= P40_AIVS:
                    s_ar_a.wait(PIPE.S)
            else:
                s_ar_a.wait(PIPE.S)

            # Persistent MegaMHC UB buffers for 40 workers (zero tail mask, 128 = 2 * 64!)
            # Separate fn_ub and out_buf (nr_bf + rms_out_ub) into distinct VEC buf_ids so:
            # (1) fn_gm MTE2 overlaps 100% with comb@res PIPE_V, and
            # (2) 240 KB new_res_gm MTE3 + rms_out_ub MTE3 overlap 100% with fn_matmul PIPE_V!
            nr_f32 = from_tensor(ub_slab, dt.float32, make_layout((R_DIM * t_dim * P40_W,)), offset=13888)
            h_in_ub = from_tensor(ub_slab, dt.float32, make_layout((t_dim * P40_W,)), offset=26176)
            fn_ub = Buffer(MemLoc.UB, dt.float32, make_layout((R_DIM * OUT_C, P40_W)))
            out_buf = Buffer(MemLoc.UB, dt.uint8, make_layout((6208,)))
            nr_bf = from_tensor(out_buf, dt.bfloat16, make_layout((t_dim * R_DIM, P40_W)), offset=0)

            # Step B: the 40 data workers can compute the local residual while
            # the control workers publish and poll. AIV 40 still owns DONE.
            if d.const_expr(has_mhc):
                if aiv >= peer_start and aiv < peer_start + WORLD_SIZE - 1:
                    peer = (rank + aiv - peer_start + 1) % WORLD_SIZE
                    _r19_exchange(window, peers, rank, peer, slot, epoch)
            else:
                if aiv == epoch_lane:
                    arrive_off = ARRIVE_OFFSET + slot * FLAG_ROW_BYTES
                    _publish(peers, rank, arrive_off, epoch)
                    _wait_for_peers(window, rank, arrive_off, (slot + 1) & (NUM_SLOTS - 1), epoch, ub_slab)
                    vec_pipe_barrier(PIPE.ALL)
            if d.const_expr(mhc_mode >= 0):
                if aiv < P40_AIVS:
                    c_off = aiv * P40_W
                    if aiv >= push_lanes:
                        _r19_residual_inputs(
                            res_ub,
                            comb_ub,
                            post_ub,
                            pre_ub,
                            gamma_ub,
                            res_gm,
                            comb_gm,
                            post_gm,
                            pre_gm,
                            gamma_gm,
                            c_off,
                        )
                    vec_pipe_barrier(PIPE.ALL)
                    mem_copy(
                        fn_ub,
                        fn_gm.reshape(OUT_C * R_DIM, H_DIM)[0 : OUT_C * R_DIM, c_off : c_off + P40_W],
                        options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP),
                    )
                    res_f = res_ub.reshape(t_dim * R_DIM * P40_W)
                    with vf(mode="simd"):
                        fm = reg.full_mask()
                        for t in dsl_range(t_dim):
                            t_r = t * R_DIM * P40_W
                            r0_lo = reg.vcast(
                                reg.vload_unpack(res_f, t_r + 0, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                dt.float32,
                                mask=fm,
                            )
                            r0_hi = reg.vcast(
                                reg.vload_unpack(res_f, t_r + 64, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                dt.float32,
                                mask=fm,
                            )
                            r1_lo = reg.vcast(
                                reg.vload_unpack(res_f, t_r + P40_W + 0, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                dt.float32,
                                mask=fm,
                            )
                            r1_hi = reg.vcast(
                                reg.vload_unpack(res_f, t_r + P40_W + 64, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                dt.float32,
                                mask=fm,
                            )
                            r2_lo = reg.vcast(
                                reg.vload_unpack(res_f, t_r + 2 * P40_W + 0, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                dt.float32,
                                mask=fm,
                            )
                            r2_hi = reg.vcast(
                                reg.vload_unpack(res_f, t_r + 2 * P40_W + 64, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                dt.float32,
                                mask=fm,
                            )
                            r3_lo = reg.vcast(
                                reg.vload_unpack(res_f, t_r + 3 * P40_W + 0, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                dt.float32,
                                mask=fm,
                            )
                            r3_hi = reg.vcast(
                                reg.vload_unpack(res_f, t_r + 3 * P40_W + 64, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                dt.float32,
                                mask=fm,
                            )
                            for r in dsl_range(R_DIM):
                                c0 = reg.vload_broadcast(comb_ub, t * 16 + r)
                                c1 = reg.vload_broadcast(comb_ub, t * 16 + 4 + r)
                                c2 = reg.vload_broadcast(comb_ub, t * 16 + 8 + r)
                                c3 = reg.vload_broadcast(comb_ub, t * 16 + 12 + r)
                                b_lo = reg.vmula(
                                    reg.vmula(
                                        reg.vmula(reg.vmul(r0_lo, c0, mask=fm), r1_lo, c1, mask=fm), r2_lo, c2, mask=fm
                                    ),
                                    r3_lo,
                                    c3,
                                    mask=fm,
                                )
                                b_hi = reg.vmula(
                                    reg.vmula(
                                        reg.vmula(reg.vmul(r0_hi, c0, mask=fm), r1_hi, c1, mask=fm), r2_hi, c2, mask=fm
                                    ),
                                    r3_hi,
                                    c3,
                                    mask=fm,
                                )
                                nr_off = (r * t_dim + t) * P40_W
                                reg.vstore(nr_f32, nr_off + 0, b_lo, fm)
                                reg.vstore(nr_f32, nr_off + 64, b_hi, fm)
                        reg.vmem_bar(mode="vst_vld")

            if d.const_expr(has_mhc):
                if aiv < P40_AIVS:
                    s_ar_a.wait(PIPE.S)
            s_ar_b.arrive(PIPE.MTE2)
            s_ar_b.wait(PIPE.MTE2)

            # Step C: Hot UB sum -> out_gm (mode -1) OR MegaMHC Phase 1 (mode 0 / 2)
            if aiv < P40_AIVS:
                c_off = aiv * P40_W
                slice_off = aiv * p40_bytes
                if aiv >= push_lanes:
                    mem_copy(from_tensor(rows, dt.bfloat16, make_layout((p40_elems,)), offset=rank * p40_bytes), buf)
                if d.const_expr(has_mhc):
                    for step in range_constexpr(1, WORLD_SIZE):
                        peer = rank ^ step
                        loc_off = DATA_OFFSET + slot * SLOT_BYTES + peer * region_bytes + slice_off
                        mem_copy(
                            from_tensor(rows, dt.bfloat16, make_layout((p40_elems,)), offset=peer * p40_bytes),
                            from_tensor(window, dt.bfloat16, make_layout((p40_elems,)), offset=loc_off),
                            options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP),
                        )
                else:
                    for peer in range_constexpr(WORLD_SIZE):
                        if rank != peer:
                            loc_off = DATA_OFFSET + slot * SLOT_BYTES + peer * region_bytes + slice_off
                            mem_copy(
                                from_tensor(rows, dt.bfloat16, make_layout((p40_elems,)), offset=peer * p40_bytes),
                                from_tensor(window, dt.bfloat16, make_layout((p40_elems,)), offset=loc_off),
                                options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP),
                            )
                if d.const_expr(mhc_mode < 0):
                    vec_pipe_barrier(PIPE.ALL)
                    _sum_p40_rows(rows, buf)
                    vec_pipe_barrier(PIPE.ALL)
                    mem_copy(
                        out_gm[0:t_dim, c_off : c_off + P40_W],
                        from_tensor(buf, dt.bfloat16, make_layout((t_dim, P40_W))),
                        options=copy_options(l2_cache_ctl=CACHE_WRITE),
                    )
                    vec_pipe_barrier(PIPE.MTE3)
                else:
                    vec_pipe_barrier(PIPE.ALL)
                    part_ub = from_tensor(ub_slab, dt.float32, make_layout((t_dim * PART_STRIDE,)), offset=85056)
                    rms_out_ub = from_tensor(out_buf, dt.float32, make_layout((8,)), offset=6144)
                    nrb_f = nr_bf.reshape(t_dim * R_DIM * P40_W)
                    with vf(mode="simd"):
                        fm = reg.full_mask()
                        z0 = reg.vdups(dt.float32(0.0), dtype=dt.float32)
                        reg.vstore(rms_out_ub, 0, z0, reg.create_mask("vl8", elem_bits=32))
                        for t in dsl_range(t_dim):
                            t_x = t * P40_W
                            t_r = t * R_DIM * P40_W
                            x_lo = reg.vcast(
                                reg.vload_unpack(rows, t_x + 0, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                dt.float32,
                                mask=fm,
                            )
                            x_hi = reg.vcast(
                                reg.vload_unpack(rows, t_x + 64, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                dt.float32,
                                mask=fm,
                            )
                            for peer in range_constexpr(1, WORLD_SIZE):
                                p_lo = reg.vload_unpack(
                                    rows, peer * p40_elems + t_x + 0, unpack_mode=reg.UnpackMode.B16_TO_B32
                                )
                                p_hi = reg.vload_unpack(
                                    rows, peer * p40_elems + t_x + 64, unpack_mode=reg.UnpackMode.B16_TO_B32
                                )
                                x_lo = reg.vadd(x_lo, reg.vcast(p_lo, dt.float32, mask=fm), mask=fm)
                                x_hi = reg.vadd(x_hi, reg.vcast(p_hi, dt.float32, mask=fm), mask=fm)
                            x_lo = reg.vcast(
                                reg.vcast(x_lo, dt.bfloat16, mask=fm, rounding=RoundingMode.RN), dt.float32, mask=fm
                            )
                            x_hi = reg.vcast(
                                reg.vcast(x_hi, dt.bfloat16, mask=fm, rounding=RoundingMode.RN), dt.float32, mask=fm
                            )
                            h_lo, h_hi, ss_hc = z0, z0, z0
                            for r in dsl_range(R_DIM):
                                nr_off = (r * t_dim + t) * P40_W
                                po = reg.vload_broadcast(post_ub, t * 4 + r)
                                pr = reg.vload_broadcast(pre_ub, t * 4 + r)
                                y_lo = reg.vmula(reg.vload(nr_f32, nr_off + 0), x_lo, po, mask=fm)
                                y_hi = reg.vmula(reg.vload(nr_f32, nr_off + 64), x_hi, po, mask=fm)
                                reg.vstore(nr_f32, nr_off + 0, y_lo, fm)
                                reg.vstore(nr_f32, nr_off + 64, y_hi, fm)
                                reg.vstore_pack(
                                    nrb_f,
                                    t_r + r * P40_W + 0,
                                    reg.vcast(y_lo, dt.bfloat16, mask=fm, rounding=RoundingMode.RN),
                                    fm,
                                    pack_mode=reg.PackMode.B32_TO_B16,
                                )
                                reg.vstore_pack(
                                    nrb_f,
                                    t_r + r * P40_W + 64,
                                    reg.vcast(y_hi, dt.bfloat16, mask=fm, rounding=RoundingMode.RN),
                                    fm,
                                    pack_mode=reg.PackMode.B32_TO_B16,
                                )
                                ss_hc = reg.vmula(reg.vmula(ss_hc, y_lo, y_lo, mask=fm), y_hi, y_hi, mask=fm)
                                h_lo = reg.vmula(h_lo, y_lo, pr, mask=fm)
                                h_hi = reg.vmula(h_hi, y_hi, pr, mask=fm)
                            reg.vstore(h_in_ub, t_x + 0, h_lo, fm)
                            reg.vstore(h_in_ub, t_x + 64, h_hi, fm)
                            reg.vstore_first(part_ub, t * PART_STRIDE + OUT_C, reg.vreduce_sum(ss_hc, mask=fm))
                            reg.vstore_first(
                                rms_out_ub,
                                t,
                                reg.vreduce_sum(reg.vmula(reg.vmul(h_lo, h_lo, mask=fm), h_hi, h_hi, mask=fm), mask=fm),
                            )
                        reg.vmem_bar(mode="vst_vld")

                    vec_sync_notify(PIPE.V, PIPE.MTE3, 2)
                    vec_sync_wait(PIPE.V, PIPE.MTE3, 2)
                    mem_copy(new_res_gm.reshape(t_dim * R_DIM, H_DIM)[0 : t_dim * R_DIM, c_off : c_off + P40_W], nr_bf)
                    mem_copy(
                        from_tensor(
                            mhc_scratch_gm, dt.float32, make_layout((8,)), offset=(rms_off_floats + aiv * 8) * 4
                        ),
                        rms_out_ub,
                    )

                    fn_f = fn_ub.reshape(R_DIM * OUT_C * P40_W)
                    with vf(mode="simd"):
                        fm = reg.full_mask()
                        for t in dsl_range(t_dim):
                            n0_lo = reg.vload(nr_f32, (0 * t_dim + t) * P40_W + 0)
                            n0_hi = reg.vload(nr_f32, (0 * t_dim + t) * P40_W + 64)
                            n1_lo = reg.vload(nr_f32, (1 * t_dim + t) * P40_W + 0)
                            n1_hi = reg.vload(nr_f32, (1 * t_dim + t) * P40_W + 64)
                            n2_lo = reg.vload(nr_f32, (2 * t_dim + t) * P40_W + 0)
                            n2_hi = reg.vload(nr_f32, (2 * t_dim + t) * P40_W + 64)
                            n3_lo = reg.vload(nr_f32, (3 * t_dim + t) * P40_W + 0)
                            n3_hi = reg.vload(nr_f32, (3 * t_dim + t) * P40_W + 64)
                            for o in dsl_range(OUT_C, unroll=2):
                                ob = o * R_DIM * P40_W
                                s0 = reg.vmul(n0_lo, reg.vload(fn_f, ob + 0 * P40_W + 0), mask=fm)
                                s1 = reg.vmul(n0_hi, reg.vload(fn_f, ob + 0 * P40_W + 64), mask=fm)
                                s2 = reg.vmul(n1_lo, reg.vload(fn_f, ob + 1 * P40_W + 0), mask=fm)
                                s3 = reg.vmul(n1_hi, reg.vload(fn_f, ob + 1 * P40_W + 64), mask=fm)
                                s0 = reg.vmula(s0, n2_lo, reg.vload(fn_f, ob + 2 * P40_W + 0), mask=fm)
                                s1 = reg.vmula(s1, n2_hi, reg.vload(fn_f, ob + 2 * P40_W + 64), mask=fm)
                                s2 = reg.vmula(s2, n3_lo, reg.vload(fn_f, ob + 3 * P40_W + 0), mask=fm)
                                s3 = reg.vmula(s3, n3_hi, reg.vload(fn_f, ob + 3 * P40_W + 64), mask=fm)
                                acc = reg.vadd(reg.vadd(s0, s1, mask=fm), reg.vadd(s2, s3, mask=fm), mask=fm)
                                reg.vstore_first(part_ub, t * PART_STRIDE + o, reg.vreduce_sum(acc, mask=fm))
                        reg.vmem_bar(mode="vst_vld")

                    dst_hc = from_tensor(
                        mhc_scratch_gm,
                        dt.float32,
                        make_layout((t_dim, PART_STRIDE), stride=(P40_AIVS * PART_STRIDE, 1)),
                        offset=aiv * PART_STRIDE * 4,
                    )
                    mem_copy(dst_hc, part_ub.reshape(t_dim, PART_STRIDE))
                    vec_pipe_barrier(PIPE.MTE3)

            # Step D: SINGLE merged BlockSync (UbMem window release + MegaMHC Phase 1->2!)
            s_ar_c.arrive(PIPE.MTE3)
            s_ar_c.wait(PIPE.MTE2)

            # Step E: 3-way parallel (DONE+epoch+1 || Dual-Token Sinkhorn || Hot-UB RMSNorm+gemm_sf!)
            if d.const_expr(mhc_mode >= 0):
                if aiv == epoch_lane:
                    scalar.vec_store_bypass(_counter(window).ptr(0), epoch + dt.uint64(1))
                    scalar.data_barrier(scope="gm")
                elif aiv >= peer_start and aiv < peer_start + WORLD_SIZE - 1:
                    peer_d = (rank + aiv - peer_start + 1) % WORLD_SIZE
                    d_addr = dt.int64(peers[peer_d]) + DONE_OFFSET + slot * FLAG_ROW_BYTES + rank * CACHE_LINE_BYTES
                    scalar.vec_store_bypass(_gm_view(d_addr, 1, dt.uint64).ptr(0), epoch)
                    scalar.data_barrier(scope="gm")
            else:
                if aiv == epoch_lane:
                    vec_pipe_barrier(PIPE.ALL)
                    _publish(peers, rank, DONE_OFFSET + slot * FLAG_ROW_BYTES, epoch)
                    scalar.vec_store_bypass(_counter(window).ptr(0), epoch + dt.uint64(1))
                    scalar.data_barrier(scope="gm")

            if d.const_expr(mhc_mode >= 0):
                if aiv < P40_AIVS:
                    c_off = aiv * P40_W
                    # Reuse dead 48 KB fn_ub (0 extra VEC buf_ids!)
                    rms_all = from_tensor(fn_ub, dt.float32, make_layout((P40_AIVS * 8,)), offset=0)
                    y_bf_ub = from_tensor(out_buf, dt.bfloat16, make_layout((t_dim, P40_W)), offset=0)
                    inv_rms_ub = from_tensor(fn_ub, dt.float32, make_layout((8,)), offset=5888)
                    mem_copy(
                        rms_all,
                        from_tensor(
                            mhc_scratch_gm, dt.float32, make_layout((P40_AIVS * 8,)), offset=rms_off_floats * 4
                        ),
                    )
                    vec_pipe_barrier(PIPE.ALL)
                    ybf_f = y_bf_ub.reshape(t_dim * P40_W)
                    if d.const_expr(mhc_mode == 2):
                        q_fp8 = from_tensor(fn_ub, dt.float8_e4m3fn, make_layout((t_dim, P40_W)), offset=5920)
                        gsf_out = from_tensor(fn_ub, dt.int16, make_layout((2, GEMM_SF_UB_STRIDE)), offset=6720)
                        q_fp8_f = q_fp8.reshape(t_dim * P40_W)
                        with vf(mode="simd"):
                            fm = reg.full_mask()
                            vl32 = reg.create_mask("vl32", elem_bits=32)
                            vl16 = reg.create_mask("vl16", elem_bits=32)
                            vl8 = reg.create_mask("vl8", elem_bits=32)
                            iot = reg.varange(dt.uint32(0), dt.uint32)
                            acc64 = reg.vadd(
                                reg.vadd(
                                    reg.vadd(reg.vload(rms_all, 0), reg.vload(rms_all, 64), mask=fm),
                                    reg.vadd(reg.vload(rms_all, 128), reg.vload(rms_all, 192), mask=fm),
                                    mask=fm,
                                ),
                                reg.vload(rms_all, 256),
                                mask=fm,
                            )
                            v32 = reg.vadd(
                                acc64, reg.vgather_reg(acc64, reg.vadds(iot, dt.uint32(32), mask=vl32)), mask=vl32
                            )
                            v16 = reg.vadd(
                                v32, reg.vgather_reg(v32, reg.vadds(iot, dt.uint32(16), mask=vl16)), mask=vl16
                            )
                            v8 = reg.vadd(v16, reg.vgather_reg(v16, reg.vadds(iot, dt.uint32(8), mask=vl8)), mask=vl8)
                            inv_v8 = reg.vdiv(
                                reg.vdups(dt.float32(1.0), dtype=dt.float32),
                                reg.vsqrt(
                                    reg.vadds(reg.vmuls(v8, dt.float32(1.0 / H_DIM), mask=vl8), norm_eps, mask=vl8),
                                    mask=vl8,
                                ),
                                mask=vl8,
                            )
                            reg.vstore(inv_rms_ub, 0, inv_v8, vl8)
                            reg.vmem_bar(mode="vst_vld")
                            g_lo = reg.vcast(
                                reg.vload_unpack(gamma_ub, 0, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                dt.float32,
                                mask=fm,
                            )
                            g_hi = reg.vcast(
                                reg.vload_unpack(gamma_ub, 64, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                dt.float32,
                                mask=fm,
                            )
                            first, _ = reg.update_mask(32, elem_bits=32)
                            high = reg.vadds(
                                reg.vbitwise_and(iot, reg.vdups(dt.uint32(31), dtype=dt.uint32), mask=fm),
                                dt.uint32(32),
                                mask=fm,
                            )
                            inv448 = reg.vdups(dt.float32(1.0 / 448.0), dtype=dt.float32)
                            tiny = reg.vdups(dt.float32(1.0e-38), dtype=dt.float32)
                            c_ceil = reg.vdups(dt.uint32(0x007FFFFF), dtype=dt.uint32)
                            c_254 = reg.vdups(dt.uint32(254), dtype=dt.uint32)
                            c_lo_pack = reg.vdups(dt.uint32(0), dtype=dt.uint32)
                            c_hi_pack = reg.vdups(dt.uint32(0), dtype=dt.uint32)
                            z0_u = reg.vdups(dt.uint32(0), dtype=dt.uint32)
                            z32_u = reg.vdups(dt.uint32(32), dtype=dt.uint32)
                            for t in dsl_range(t_dim):
                                ir = reg.vload_broadcast(inv_rms_ub, t)
                                h_lo = reg.vmul(reg.vmul(reg.vload(h_in_ub, t * P40_W + 0), ir, mask=fm), g_lo, mask=fm)
                                h_hi = reg.vmul(
                                    reg.vmul(reg.vload(h_in_ub, t * P40_W + 64), ir, mask=fm), g_hi, mask=fm
                                )
                                bf_lo = reg.vcast(h_lo, dt.bfloat16, mask=fm, rounding=RoundingMode.RN)
                                bf_hi = reg.vcast(h_hi, dt.bfloat16, mask=fm, rounding=RoundingMode.RN)
                                reg.vstore_pack(ybf_f, t * P40_W + 0, bf_lo, fm, pack_mode=reg.PackMode.B32_TO_B16)
                                reg.vstore_pack(ybf_f, t * P40_W + 64, bf_hi, fm, pack_mode=reg.PackMode.B32_TO_B16)

                                f0 = reg.vcast(bf_lo, dt.float32, mask=fm)
                                m0 = reg.vabs(f0, mask=fm)
                                p0 = reg.vselect(
                                    reg.vdup(reg.vreduce_max(m0, mask=first), mask=fm),
                                    reg.vdup(reg.vreduce_max(reg.vgather_reg(m0, high), mask=first), mask=fm),
                                    cond_mask=first,
                                )
                                su0 = reg.vreinterpret(
                                    reg.vmul(reg.vmax(p0, tiny, mask=fm), inv448, mask=fm), dt.uint32
                                )
                                c0 = reg.vmin(reg.vshr(reg.vadd(su0, c_ceil, mask=fm), 23, mask=fm), c_254, mask=fm)
                                q0 = reg.vcast(
                                    reg.vmul(
                                        f0,
                                        reg.vreinterpret(
                                            reg.vshl(reg.vsub(c_254, c0, mask=fm), 23, mask=fm), dt.float32
                                        ),
                                        mask=fm,
                                    ),
                                    dt.float8_e4m3fn,
                                    mask=fm,
                                    saturate=True,
                                )
                                reg.vstore_pack(q_fp8_f, t * P40_W + 0, q0, fm, pack_mode=reg.PackMode.B32_TO_B8)
                                g0_pair = reg.vbitwise_or(
                                    reg.vgather_reg(c0, z0_u),
                                    reg.vshl(reg.vgather_reg(c0, z32_u), 8, mask=vl8),
                                    mask=vl8,
                                )
                                c_lo_pack = reg.vselect(
                                    g0_pair, c_lo_pack, cond_mask=reg.veqs(iot, dt.uint32(t), mask=vl8)
                                )

                                f1 = reg.vcast(bf_hi, dt.float32, mask=fm)
                                m1 = reg.vabs(f1, mask=fm)
                                p1 = reg.vselect(
                                    reg.vdup(reg.vreduce_max(m1, mask=first), mask=fm),
                                    reg.vdup(reg.vreduce_max(reg.vgather_reg(m1, high), mask=first), mask=fm),
                                    cond_mask=first,
                                )
                                su1 = reg.vreinterpret(
                                    reg.vmul(reg.vmax(p1, tiny, mask=fm), inv448, mask=fm), dt.uint32
                                )
                                c1 = reg.vmin(reg.vshr(reg.vadd(su1, c_ceil, mask=fm), 23, mask=fm), c_254, mask=fm)
                                q1 = reg.vcast(
                                    reg.vmul(
                                        f1,
                                        reg.vreinterpret(
                                            reg.vshl(reg.vsub(c_254, c1, mask=fm), 23, mask=fm), dt.float32
                                        ),
                                        mask=fm,
                                    ),
                                    dt.float8_e4m3fn,
                                    mask=fm,
                                    saturate=True,
                                )
                                reg.vstore_pack(q_fp8_f, t * P40_W + 64, q1, fm, pack_mode=reg.PackMode.B32_TO_B8)
                                g1_pair = reg.vbitwise_or(
                                    reg.vgather_reg(c1, z0_u),
                                    reg.vshl(reg.vgather_reg(c1, z32_u), 8, mask=vl8),
                                    mask=vl8,
                                )
                                c_hi_pack = reg.vselect(
                                    g1_pair, c_hi_pack, cond_mask=reg.veqs(iot, dt.uint32(t), mask=vl8)
                                )
                            reg.vstore_pack(
                                gsf_out.reshape(64),
                                0,
                                reg.vreinterpret_lanes(c_lo_pack, dt.int16),
                                vl8,
                                pack_mode=reg.PackMode.B32_TO_B16,
                            )
                            reg.vstore_pack(
                                gsf_out.reshape(64),
                                GEMM_SF_UB_STRIDE,
                                reg.vreinterpret_lanes(c_hi_pack, dt.int16),
                                vl8,
                                pack_mode=reg.PackMode.B32_TO_B16,
                            )
                            reg.vmem_bar(mode="vst_vld")
                        mem_copy(y_bf16_gm[0:t_dim, c_off : c_off + P40_W], y_bf_ub)
                        mem_copy(y_fp8_gm[0:t_dim, c_off : c_off + P40_W], q_fp8)
                        target = from_tensor(
                            y_sf_gm, dt.int16, make_layout((2, gsf_col_stride)), offset=aiv * 2 * gsf_col_stride * 2
                        )
                        if d.const_expr(gsf_col_stride == GEMM_SF_UB_STRIDE):
                            mem_copy(target, gsf_out)
                        else:
                            mem_copy(target, gsf_out[None, :gsf_col_stride])
                    else:
                        with vf(mode="simd"):
                            fm = reg.full_mask()
                            vl32 = reg.create_mask("vl32", elem_bits=32)
                            vl16 = reg.create_mask("vl16", elem_bits=32)
                            vl8 = reg.create_mask("vl8", elem_bits=32)
                            iot = reg.varange(dt.uint32(0), dt.uint32)
                            acc64 = reg.vadd(
                                reg.vadd(
                                    reg.vadd(reg.vload(rms_all, 0), reg.vload(rms_all, 64), mask=fm),
                                    reg.vadd(reg.vload(rms_all, 128), reg.vload(rms_all, 192), mask=fm),
                                    mask=fm,
                                ),
                                reg.vload(rms_all, 256),
                                mask=fm,
                            )
                            v32 = reg.vadd(
                                acc64, reg.vgather_reg(acc64, reg.vadds(iot, dt.uint32(32), mask=vl32)), mask=vl32
                            )
                            v16 = reg.vadd(
                                v32, reg.vgather_reg(v32, reg.vadds(iot, dt.uint32(16), mask=vl16)), mask=vl16
                            )
                            v8 = reg.vadd(v16, reg.vgather_reg(v16, reg.vadds(iot, dt.uint32(8), mask=vl8)), mask=vl8)
                            inv_v8 = reg.vdiv(
                                reg.vdups(dt.float32(1.0), dtype=dt.float32),
                                reg.vsqrt(
                                    reg.vadds(reg.vmuls(v8, dt.float32(1.0 / H_DIM), mask=vl8), norm_eps, mask=vl8),
                                    mask=vl8,
                                ),
                                mask=vl8,
                            )
                            reg.vstore(inv_rms_ub, 0, inv_v8, vl8)
                            reg.vmem_bar(mode="vst_vld")
                            g_lo = reg.vcast(
                                reg.vload_unpack(gamma_ub, 0, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                dt.float32,
                                mask=fm,
                            )
                            g_hi = reg.vcast(
                                reg.vload_unpack(gamma_ub, 64, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                dt.float32,
                                mask=fm,
                            )
                            for t in dsl_range(t_dim):
                                ir = reg.vload_broadcast(inv_rms_ub, t)
                                h_lo = reg.vmul(reg.vmul(reg.vload(h_in_ub, t * P40_W + 0), ir, mask=fm), g_lo, mask=fm)
                                h_hi = reg.vmul(
                                    reg.vmul(reg.vload(h_in_ub, t * P40_W + 64), ir, mask=fm), g_hi, mask=fm
                                )
                                bf_lo = reg.vcast(h_lo, dt.bfloat16, mask=fm, rounding=RoundingMode.RN)
                                bf_hi = reg.vcast(h_hi, dt.bfloat16, mask=fm, rounding=RoundingMode.RN)
                                reg.vstore_pack(ybf_f, t * P40_W + 0, bf_lo, fm, pack_mode=reg.PackMode.B32_TO_B16)
                                reg.vstore_pack(ybf_f, t * P40_W + 64, bf_hi, fm, pack_mode=reg.PackMode.B32_TO_B16)
                            reg.vmem_bar(mode="vst_vld")
                        mem_copy(y_bf16_gm[0:t_dim, c_off : c_off + P40_W], y_bf_ub)
                    vec_pipe_barrier(PIPE.MTE3)
                elif aiv >= sink_start and aiv < peer_start:
                    pair_id = aiv - sink_start
                    tok0 = pair_id * 2
                    p_pair = from_tensor(ub_slab, dt.float32, make_layout((2 * P40_AIVS * PART_STRIDE,)), offset=256)
                    if d.const_expr(t_dim == 6):
                        mem_copy(
                            p_pair,
                            from_tensor(
                                mhc_scratch_gm,
                                dt.float32,
                                make_layout((2 * P40_AIVS * PART_STRIDE,)),
                                offset=tok0 * P40_AIVS * PART_STRIDE * 4,
                            ),
                        )
                    else:
                        if pair_id < 2:
                            mem_copy(
                                p_pair,
                                from_tensor(
                                    mhc_scratch_gm,
                                    dt.float32,
                                    make_layout((2 * P40_AIVS * PART_STRIDE,)),
                                    offset=tok0 * P40_AIVS * PART_STRIDE * 4,
                                ),
                            )
                        else:
                            mem_copy(
                                p_pair[: P40_AIVS * PART_STRIDE],
                                from_tensor(
                                    mhc_scratch_gm,
                                    dt.float32,
                                    make_layout((P40_AIVS * PART_STRIDE,)),
                                    offset=4 * P40_AIVS * PART_STRIDE * 4,
                                ),
                            )
                            mem_copy(
                                p_pair[P40_AIVS * PART_STRIDE : 2 * P40_AIVS * PART_STRIDE],
                                from_tensor(
                                    mhc_scratch_gm,
                                    dt.float32,
                                    make_layout((P40_AIVS * PART_STRIDE,)),
                                    offset=4 * P40_AIVS * PART_STRIDE * 4,
                                ),
                            )
                    vec_pipe_barrier(PIPE.ALL)
                    out_pre = from_tensor(ub_slab, dt.float32, make_layout((8,)), offset=10496)
                    out_post = from_tensor(ub_slab, dt.float32, make_layout((8,)), offset=10560)
                    out_comb = from_tensor(ub_slab, dt.float32, make_layout((32,)), offset=10624)
                    with vf(mode="simd"):
                        fm = reg.full_mask()
                        vl32 = reg.create_mask("vl32", elem_bits=32)
                        vl8 = reg.create_mask("vl8", elem_bits=32)
                        iot = reg.varange(dt.uint32(0), dt.uint32)
                        s0 = reg.vload(p_pair, 0)
                        s1 = reg.vload(p_pair, P40_AIVS * PART_STRIDE)
                        for kk in dsl_range(1, 20, unroll=4):
                            s0 = reg.vadd(s0, reg.vload(p_pair, kk * 64), mask=fm)
                            s1 = reg.vadd(s1, reg.vload(p_pair, P40_AIVS * PART_STRIDE + kk * 64), mask=fm)
                        hi32 = reg.vadds(iot, dt.uint32(32), mask=vl32)
                        acc0 = reg.vadd(s0, reg.vgather_reg(s0, hi32), mask=vl32)
                        acc1 = reg.vadd(s1, reg.vgather_reg(s1, hi32), mask=vl32)
                        is_lo32 = reg.vlts(iot, dt.uint32(32), mask=fm)
                        iot_m32 = reg.vbitwise_and(iot, reg.vdups(dt.uint32(31), dtype=dt.uint32), mask=fm)
                        acc64 = reg.vselect(acc0, reg.vgather_reg(acc1, iot_m32), cond_mask=is_lo32)
                        ss_idx = reg.vselect(
                            reg.vdups(dt.uint32(OUT_C), dtype=dt.uint32),
                            reg.vdups(dt.uint32(32 + OUT_C), dtype=dt.uint32),
                            cond_mask=is_lo32,
                        )
                        inv_hc = reg.vdiv(
                            reg.vdups(dt.float32(1.0), dtype=dt.float32),
                            reg.vsqrt(
                                reg.vadds(
                                    reg.vmuls(reg.vgather_reg(acc64, ss_idx), dt.float32(1.0 / K_MHC), mask=fm),
                                    norm_eps,
                                    mask=fm,
                                ),
                                mask=fm,
                            ),
                            mask=fm,
                        )
                        sc_vec = reg.vselect(
                            reg.vload_broadcast(sc_ub, 0),
                            reg.vselect(
                                reg.vload_broadcast(sc_ub, 1),
                                reg.vload_broadcast(sc_ub, 2),
                                cond_mask=reg.vlts(iot_m32, dt.uint32(8), mask=fm),
                            ),
                            cond_mask=reg.vlts(iot_m32, dt.uint32(4), mask=fm),
                        )
                        logits64 = reg.vmula(
                            reg.vgather_reg(reg.vload(bs_ub, 0), iot_m32),
                            reg.vmul(acc64, inv_hc, mask=fm),
                            sc_vec,
                            mask=fm,
                        )
                        pre_idx = reg.vadd(
                            reg.vbitwise_and(iot, reg.vdups(dt.uint32(3), dtype=dt.uint32), mask=vl8),
                            reg.vshl(
                                reg.vbitwise_and(iot, reg.vdups(dt.uint32(4), dtype=dt.uint32), mask=vl8), 3, mask=vl8
                            ),
                            mask=vl8,
                        )
                        z0 = reg.vdups(dt.float32(0.0), dtype=dt.float32)
                        one = reg.vdups(dt.float32(1.0), dtype=dt.float32)
                        reg.vstore(
                            out_pre,
                            0,
                            reg.vadds(
                                reg.vdiv(
                                    one,
                                    reg.vadds(
                                        reg.vexp_sub(z0, reg.vgather_reg(logits64, pre_idx), mask=vl8),
                                        dt.float32(1.0),
                                        mask=vl8,
                                    ),
                                    mask=vl8,
                                ),
                                hc_eps,
                                mask=vl8,
                            ),
                            vl8,
                        )
                        reg.vstore(
                            out_post,
                            0,
                            reg.vmuls(
                                reg.vdiv(
                                    one,
                                    reg.vadds(
                                        reg.vexp_sub(
                                            z0,
                                            reg.vgather_reg(logits64, reg.vadds(pre_idx, dt.uint32(4), mask=vl8)),
                                            mask=vl8,
                                        ),
                                        dt.float32(1.0),
                                        mask=vl8,
                                    ),
                                    mask=vl8,
                                ),
                                dt.float32(2.0),
                                mask=vl8,
                            ),
                            vl8,
                        )
                        comb_idx = reg.vadds(
                            reg.vadd(
                                reg.vbitwise_and(iot, reg.vdups(dt.uint32(15), dtype=dt.uint32), mask=vl32),
                                reg.vshl(
                                    reg.vbitwise_and(iot, reg.vdups(dt.uint32(16), dtype=dt.uint32), mask=vl32),
                                    1,
                                    mask=vl32,
                                ),
                                mask=vl32,
                            ),
                            dt.uint32(8),
                            mask=vl32,
                        )
                        comb_l = reg.vgather_reg(logits64, comb_idx)
                        r_s1 = reg.vbitwise_xor(iot, reg.vdups(dt.uint32(1), dtype=dt.uint32), mask=vl32)
                        r_s2 = reg.vbitwise_xor(iot, reg.vdups(dt.uint32(2), dtype=dt.uint32), mask=vl32)
                        c_s1 = reg.vbitwise_xor(iot, reg.vdups(dt.uint32(4), dtype=dt.uint32), mask=vl32)
                        c_s2 = reg.vbitwise_xor(iot, reg.vdups(dt.uint32(8), dtype=dt.uint32), mask=vl32)
                        rm1 = reg.vmax(comb_l, reg.vgather_reg(comb_l, r_s1), mask=vl32)
                        mv = reg.vexp_sub(comb_l, reg.vmax(rm1, reg.vgather_reg(rm1, r_s2), mask=vl32), mask=vl32)
                        p = reg.vadd(mv, reg.vgather_reg(mv, r_s1), mask=vl32)
                        mv = reg.vadds(
                            reg.vdiv(mv, reg.vadd(p, reg.vgather_reg(p, r_s2), mask=vl32), mask=vl32), hc_eps, mask=vl32
                        )
                        q = reg.vadd(mv, reg.vgather_reg(mv, c_s1), mask=vl32)
                        mv = reg.vdiv(
                            mv,
                            reg.vadds(reg.vadd(q, reg.vgather_reg(q, c_s2), mask=vl32), hc_eps, mask=vl32),
                            mask=vl32,
                        )
                        for _ in dsl_range(ITERS_MHC - 1):
                            p = reg.vadd(mv, reg.vgather_reg(mv, r_s1), mask=vl32)
                            mv = reg.vdiv(
                                mv,
                                reg.vadds(reg.vadd(p, reg.vgather_reg(p, r_s2), mask=vl32), hc_eps, mask=vl32),
                                mask=vl32,
                            )
                            q = reg.vadd(mv, reg.vgather_reg(mv, c_s1), mask=vl32)
                            mv = reg.vdiv(
                                mv,
                                reg.vadds(reg.vadd(q, reg.vgather_reg(q, c_s2), mask=vl32), hc_eps, mask=vl32),
                                mask=vl32,
                            )
                        reg.vstore(out_comb, 0, mv, vl32)
                        reg.vmem_bar(mode="vst_vld")
                    if d.const_expr(t_dim == 6):
                        mem_copy(from_tensor(new_pre_gm, dt.float32, make_layout((8,)), offset=pair_id * 32), out_pre)
                        mem_copy(from_tensor(new_post_gm, dt.float32, make_layout((8,)), offset=pair_id * 32), out_post)
                        mem_copy(
                            from_tensor(new_comb_gm, dt.float32, make_layout((32,)), offset=pair_id * 128), out_comb
                        )
                    else:
                        if pair_id < 2:
                            mem_copy(
                                from_tensor(new_pre_gm, dt.float32, make_layout((8,)), offset=pair_id * 32), out_pre
                            )
                            mem_copy(
                                from_tensor(new_post_gm, dt.float32, make_layout((8,)), offset=pair_id * 32), out_post
                            )
                            mem_copy(
                                from_tensor(new_comb_gm, dt.float32, make_layout((32,)), offset=pair_id * 128), out_comb
                            )
                        else:
                            mem_copy(from_tensor(new_pre_gm, dt.float32, make_layout((4,)), offset=4 * 16), out_pre[:4])
                            mem_copy(
                                from_tensor(new_post_gm, dt.float32, make_layout((4,)), offset=4 * 16), out_post[:4]
                            )
                            mem_copy(
                                from_tensor(new_comb_gm, dt.float32, make_layout((16,)), offset=4 * 64), out_comb[:16]
                            )
                    vec_pipe_barrier(PIPE.MTE3)

            set_ctrl(saved)

    return _combine_push40_mhc_epilogue


@cache
def compile_w4b_standalone(spec: FusedLayerSpec, grid: CoreGrid = TRACK_F_GRID):
    """Compile local FP4 plus Push-40 mHC as one standalone device launch."""
    import cannbotdsl as d
    from cannbotdsl import PIPE, Tensor, host, is_aic, is_aiv, kernel
    from cannbotdsl import dtypes as dt
    from cannbotdsl.ops.sync import BlockSync, onchip_rewind, vec_pipe_barrier

    from ..moe.fp4_moe import (
        DEDUP_META_I32 as FP4_META,
    )
    from ..moe.fp4_moe import (
        DSPARK_EXPERTS,
        DSPARK_ROUTES,
        TARGET_EXPERTS,
        TARGET_ROUTES,
        build_fp4_moe_stage,
    )
    from ..moe.fp4_moe import (
        KP as FP4_KP,
    )
    from ..moe.fp4_moe import (
        LIVE_K as FP4_LK,
    )
    from ..moe.fp4_moe import (
        N_UP as FP4_NUP,
    )

    t_dim = spec.num_tokens
    mhc_mode = spec.w4b_mhc_mode
    draft = t_dim == 5
    FP4_E = DSPARK_EXPERTS if draft else TARGET_EXPERTS
    FP4_R = DSPARK_ROUTES if draft else TARGET_ROUTES
    FP4_S = spec.fp4_moe.slices
    gsf_bytes = (H_DIM // 64) * spec.w4b_gsf_stride * 2
    use_fast_gate = not draft and spec.fp4_moe.fast_gate
    resident_aic = grid.num_aic
    fp4_moe_body = build_fp4_moe_stage(spec, grid=grid)
    epilogue = build_w4b_stage(spec, grid=grid)

    class StandaloneFP4Push40:
        @property
        def specs(self):
            ts = d.TensorSpec
            return [
                ts((FP4_R,), dt.int64),
                ts((t_dim, H_DIM), dt.uint8),
                ts((t_dim, H_DIM // 32), dt.uint8),
                ts((t_dim * FP4_S, H_DIM // 2), dt.uint8),
                ts((t_dim * FP4_S, H_DIM // 32), dt.uint8),
                ts((FP4_E * FP4_NUP * H_DIM // 2,), dt.uint8),
                ts((FP4_E * FP4_NUP * (H_DIM // 32),), dt.uint8),
                ts((FP4_R * t_dim * FP4_S, FP4_NUP), dt.bfloat16),
                ts((FP4_R * 16, FP4_KP // 2), dt.uint8),
                ts((FP4_R * 16, 32), dt.uint8),
                ts((FP4_E * H_DIM * FP4_KP // 2,), dt.uint8),
                ts((FP4_E * H_DIM * (FP4_KP // 32),), dt.uint8),
                ts((4 * t_dim, H_DIM), dt.bfloat16),
                ts((FP4_R,), dt.float32),
                ts((2 * FP4_LK * H_DIM,), dt.uint8),
                ts((2 * FP4_LK * (H_DIM // 32),), dt.uint8),
                ts((4 * t_dim, FP4_NUP), dt.float32),
                ts((t_dim, FP4_KP), dt.uint8),
                ts((t_dim, FP4_KP // 32), dt.uint8),
                ts((H_DIM * FP4_KP,), dt.uint8),
                ts((H_DIM * (FP4_KP // 32),), dt.uint8),
                ts((t_dim, H_DIM), dt.bfloat16),
                ts((FP4_META,), dt.int32),
                ts((t_dim, H_DIM), dt.bfloat16),
                ts((t_dim, H_DIM), dt.bfloat16),
                ts((FP4_E, H_DIM), dt.bfloat16),
                ts((t_dim, 8 * FP4_E), dt.float32),
                ts((FP4_E,), dt.float32),
                ts((FP4_E,), dt.float32),
                ts((t_dim,), dt.uint8),
                dt.float32,
                ts((WINDOW_BYTES,), dt.uint8),
                dt.uint64,
                ts((t_dim, R_DIM, H_DIM), dt.bfloat16),
                ts((t_dim, R_DIM), dt.float32),
                ts((t_dim, R_DIM), dt.float32),
                ts((t_dim, R_DIM, R_DIM), dt.float32),
                ts((OUT_C, K_MHC), dt.float32),
                ts((3,), dt.float32),
                ts((OUT_C,), dt.float32),
                ts((H_DIM,), dt.bfloat16),
                ts((SCRATCH_FLOATS,), dt.float32),
                ts((t_dim, R_DIM, H_DIM), dt.bfloat16),
                ts((t_dim, R_DIM), dt.float32),
                ts((t_dim, R_DIM), dt.float32),
                ts((t_dim, R_DIM, R_DIM), dt.float32),
                ts((t_dim, H_DIM), dt.bfloat16),
                ts((t_dim, H_DIM), dt.float8_e4m3fn),
                ts((gsf_bytes,), dt.uint8),
                dt.float32,
                dt.float32,
            ]

        @kernel(schedmode=1)
        def fused(
            self,
            ids,
            x,
            sx,
            x_fp4,
            sx_fp4,
            b,
            sb,
            gu4,
            q4,
            sf4,
            c,
            sc,
            part24,
            prob,
            a,
            sa,
            gu_s,
            q_s,
            sf_s,
            z,
            sz,
            shared,
            meta_gm,
            out,
            x_bf,
            gw,
            logits,
            text,
            visual,
            img,
            multiplier: dt.float32,
            window,
            rank_id: dt.uint64,
            res_gm,
            pre_gm,
            post_gm,
            comb_gm,
            fn_gm,
            scale_gm,
            base_gm,
            gamma_gm,
            mhc_scratch_gm,
            new_res_gm,
            new_pre_gm,
            new_post_gm,
            new_comb_gm,
            y_bf16_gm,
            y_fp8_gm,
            y_sf_gm,
            norm_eps: dt.float32,
            hc_eps: dt.float32,
        ):
            fp4_moe_body(
                ids,
                x,
                sx,
                x_fp4,
                sx_fp4,
                b,
                sb,
                gu4,
                q4,
                sf4,
                c,
                sc,
                part24,
                prob,
                a,
                sa,
                gu_s,
                q_s,
                sf_s,
                z,
                sz,
                shared,
                meta_gm,
                x_bf,
                gw,
                logits,
                text,
                visual,
                img,
                multiplier,
                gated=True,
                fast_gate=use_fast_gate,
                pre_gated=False,
                window=window,
                rank_id=rank_id,
                wave0_push=True,
            )
            if d.const_expr(mhc_mode < 0):
                if is_aic():
                    BlockSync("all_cube_to_vec", flag_id=sync_contract.W4B_STANDALONE_C2V).arrive(PIPE.FIXPIPE)
                elif is_aiv():
                    BlockSync("all_cube_to_vec", flag_id=sync_contract.W4B_STANDALONE_C2V).wait(PIPE.S)
            if is_aiv():
                vec_pipe_barrier(PIPE.MTE3)
                p8_sync = BlockSync("all_vec_to_vec", flag_id=sync_contract.W4B_STANDALONE_P8_SYNC)
                p8_sync.arrive(PIPE.MTE3)
                p8_sync.wait(PIPE.S)
            onchip_rewind()
            epilogue(
                part24,
                shared,
                out,
                prob,
                multiplier,
                window,
                rank_id,
                res_gm,
                pre_gm,
                post_gm,
                comb_gm,
                fn_gm,
                scale_gm,
                base_gm,
                gamma_gm,
                mhc_scratch_gm,
                new_res_gm,
                new_pre_gm,
                new_post_gm,
                new_comb_gm,
                y_bf16_gm,
                y_fp8_gm,
                y_sf_gm,
                norm_eps,
                hc_eps,
                mhc_mode,
            )

        @host
        def run(
            self,
            ids: Tensor,
            x: Tensor,
            sx: Tensor,
            x_fp4: Tensor,
            sx_fp4: Tensor,
            b: Tensor,
            sb: Tensor,
            gu4: Tensor,
            q4: Tensor,
            sf4: Tensor,
            c: Tensor,
            sc: Tensor,
            part24: Tensor,
            prob: Tensor,
            a: Tensor,
            sa: Tensor,
            gu_s: Tensor,
            q_s: Tensor,
            sf_s: Tensor,
            z: Tensor,
            sz: Tensor,
            shared: Tensor,
            meta_gm: Tensor,
            out: Tensor,
            x_bf: Tensor,
            gw: Tensor,
            logits: Tensor,
            text: Tensor,
            visual: Tensor,
            img: Tensor,
            multiplier: dt.float32,
            window: Tensor,
            rank_id: dt.uint64,
            res_gm: Tensor,
            pre_gm: Tensor,
            post_gm: Tensor,
            comb_gm: Tensor,
            fn_gm: Tensor,
            scale_gm: Tensor,
            base_gm: Tensor,
            gamma_gm: Tensor,
            mhc_scratch_gm: Tensor,
            new_res_gm: Tensor,
            new_pre_gm: Tensor,
            new_post_gm: Tensor,
            new_comb_gm: Tensor,
            y_bf16_gm: Tensor,
            y_fp8_gm: Tensor,
            y_sf_gm: Tensor,
            norm_eps: dt.float32,
            hc_eps: dt.float32,
        ):
            self.fused[resident_aic](
                ids,
                x,
                sx,
                x_fp4,
                sx_fp4,
                b,
                sb,
                gu4,
                q4,
                sf4,
                c,
                sc,
                part24,
                prob,
                a,
                sa,
                gu_s,
                q_s,
                sf_s,
                z,
                sz,
                shared,
                meta_gm,
                out,
                x_bf,
                gw,
                logits,
                text,
                visual,
                img,
                multiplier,
                window,
                rank_id,
                res_gm,
                pre_gm,
                post_gm,
                comb_gm,
                fn_gm,
                scale_gm,
                base_gm,
                gamma_gm,
                mhc_scratch_gm,
                new_res_gm,
                new_pre_gm,
                new_post_gm,
                new_comb_gm,
                y_bf16_gm,
                y_fp8_gm,
                y_sf_gm,
                norm_eps,
                hc_eps,
            )

    k = StandaloneFP4Push40()
    return d.compile(k.run, *k.specs)
