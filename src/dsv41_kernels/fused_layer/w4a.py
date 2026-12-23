# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Attention epilogue, Push-32 UbMem reduction and MegaMHC.

Each of the 32 logical stripes owns 160 columns and one partial reduction
record. A Cube and its two AIVs iterate over matching stripes before signalling
the next phase. Only the resident odd AIVs selected by CoreGrid publish peer
releases, advance the epoch or run the three Sinkhorn row pairs.
"""

from functools import cache

import cannbotdsl as dsl
from cannbotdsl import (
    PIPE,
    Buffer,
    Constexpr,
    MemLoc,
    copy_options,
    dtypes,
    get_block_idx,
    get_ctrl,
    get_subblock_id,
    get_system_cycle,
    is_aic,
    is_aiv,
    jit,
    mem_copy,
    scalar,
    set_ctrl,
)
from cannbotdsl import range as dsl_range
from cannbotdsl.lang import vf
from cannbotdsl.lang.constexpr import range_constexpr
from cannbotdsl.ops import reg
from cannbotdsl.ops.cube import enable_fp8, set_fp32_mode, set_mmad_direction
from cannbotdsl.ops.matmul import matmul as dsl_matmul
from cannbotdsl.ops.reg.cast import RegLayout, RoundingMode
from cannbotdsl.ops.sync import (
    BlockSync,
    cube_pipe_barrier,
    cube_sync_notify,
    cube_sync_wait,
    onchip_rewind,
    vec_pipe_barrier,
    vec_sync_notify,
    vec_sync_wait,
)
from cannbotdsl.ring_buffer import RingBuffer
from cannbotdsl.tensor import from_tensor, make_layout, make_pointer, make_tensor, tile_slice

from .._internal import sync_contract
from .._internal.core_grid import TRACK_F_GRID, TRACK_OWNERS, CoreGrid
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
from .spec import BackEndKind, FusedLayerSpec

T = 6
SUPPORTED_TOKENS = (5, 6)
TILE_M = 16
HEADS = 8
HEAD_DIM = 512
ROPE_DIM = 64
F_DIM = 4096
O_LORA = 1024
H_DIM = 5120
R_DIM = 4
K_MHC = R_DIM * H_DIM
OUT_C = 24
ITERS_MHC = 20
# P32 is the wire layout and FP32 reduction order shared by all peers.
# Changing the physical launch count must not change this partition count.
FP32_LANES = 64

P32_W = H_DIM // TRACK_OWNERS  # 160 = 64 + 64 + 32
P32_W_PAD = 192  # 3 * 64 FP32 lanes
P32_ELEMS = T * P32_W
P32_BYTES = P32_ELEMS * BF16_BYTES
REGION_BYTES = T * H_DIM * BF16_BYTES

CACHE_READ = 2
CACHE_WRITE = 0
CACHE_NOTALLOC_KEEP = 4
POLL_PAUSE_CYCLES = 32
FP4_CTRL_CLEAR_MASK = (1 << 56) | (1 << 48)

# MegaMHC scratch layout for 32 sub==0 workers.
PART_STRIDE = 32
PART_FLOATS = T * TRACK_OWNERS * PART_STRIDE  # 6 * 32 * 32 = 6144
RMS_OFF_FLOATS = PART_FLOATS
RMS_FLOATS = TRACK_OWNERS * 8  # 256
HIN_OFF_FLOATS = RMS_OFF_FLOATS + RMS_FLOATS
HIN_FLOATS = T * H_DIM  # 30720
SCRATCH_FLOATS = HIN_OFF_FLOATS + HIN_FLOATS

# Mode 1 Phase 2: 30 AIVs (6 tokens x 5 chunks x 1024 cols -> 32B aligned routed_sf).
P2_CHUNKS = 5
P2_W = H_DIM // P2_CHUNKS
P2_AIVS = T * P2_CHUNKS

dt = dtypes
LINE_WORDS = CACHE_LINE_BYTES // 8
ROW_WORDS = WORLD_SIZE * LINE_WORDS


@jit
def _gm_view(address, count: Constexpr[int], dtype: Constexpr):
    return make_tensor(make_pointer(dtype, address, MemLoc.GM), make_layout((count,)))


@jit
def _scalar_to_dma():
    scalar.data_barrier()
    vec_sync_notify(PIPE.S, PIPE.MTE2, sync_contract.W4A_DMA_EVENT)
    vec_sync_wait(PIPE.S, PIPE.MTE2, sync_contract.W4A_DMA_EVENT)


@jit
def _dma_to_scalar():
    vec_sync_notify(PIPE.MTE2, PIPE.S, sync_contract.W4A_DMA_EVENT)
    vec_sync_wait(PIPE.MTE2, PIPE.S, sync_contract.W4A_DMA_EVENT)
    scalar.data_barrier(scope="ub")


@jit
def _peer_table(window):
    return from_tensor(window, dtypes.uint32, make_layout((2 * WORLD_SIZE,)), offset=PEER_TABLE_OFFSET)


@jit
def _counter(window):
    return from_tensor(window, dtypes.uint64, make_layout((1,)), offset=EPOCH_OFFSET)


@jit
def _publish(peers, rank, offset, epoch):
    for step in range_constexpr(1, WORLD_SIZE):
        peer = (rank + step) % WORLD_SIZE
        flag = _gm_view(dtypes.int64(peers[peer]) + offset + rank * CACHE_LINE_BYTES, 1, dtypes.uint64)
        scalar.vec_store_bypass(flag.ptr(0), epoch)
    scalar.data_barrier(scope="gm")


@jit
def _wait_for_peers(window, rank, arrive_offset, next_slot, epoch):
    arrive = from_tensor(window, dtypes.uint32, make_layout((2 * ROW_WORDS,)), offset=arrive_offset)
    done = from_tensor(
        window, dtypes.uint32, make_layout((2 * ROW_WORDS,)), offset=DONE_OFFSET + next_slot * FLAG_ROW_BYTES
    )
    arrivals = Buffer(MemLoc.UB, dtypes.uint64, make_layout((ROW_WORDS,)))
    releases = Buffer(MemLoc.UB, dtypes.uint64, make_layout((ROW_WORDS,)))
    arrive_dma = from_tensor(arrivals, dtypes.uint32, make_layout((2 * ROW_WORDS,)))
    done_dma = from_tensor(releases, dtypes.uint32, make_layout((2 * ROW_WORDS,)))
    previous = dtypes.uint64(0)
    if epoch >= dtypes.uint64(NUM_SLOTS):
        previous = epoch - dtypes.uint64(NUM_SLOTS - 1)
    ready = dtypes.int32(0)
    while ready == 0:
        _scalar_to_dma()
        mem_copy(arrive_dma, arrive, options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP))
        mem_copy(done_dma, done, options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP))
        _dma_to_scalar()
        ready = dtypes.int32(1)
        for peer in range_constexpr(WORLD_SIZE):
            if rank != peer:
                if arrivals[peer * LINE_WORDS] < epoch or releases[peer * LINE_WORDS] < previous:
                    ready = dtypes.int32(0)
        if ready == 0:
            until = get_system_cycle() + 8
            while get_system_cycle() < until:
                pass
    _scalar_to_dma()


@cache
def build_w4a_stage(spec: FusedLayerSpec, *, after_mla: bool = False, grid: CoreGrid = TRACK_F_GRID):
    """Return native W4A with explicit retained WO_A L1 views when after MLA."""
    resident_aic = grid.num_aic
    epoch_owner = grid.epoch_owner
    sink_start = grid.sink_start
    num_tokens = spec.num_tokens
    quant_mode = spec.quant_mode
    n1_full = spec.back_end == BackEndKind.W4A_N1_FULL
    n1_head = spec.back_end != BackEndKind.W4A_ONLY
    is_draft_n1 = n1_full and num_tokens == 5
    use_p2_quant_path = quant_mode == 1 or is_draft_n1
    use_fast_gate = spec.fp4_moe.fast_gate and not is_draft_n1
    use_sh_early = spec.n1_sh_early
    use_front_prefetch = spec.w4a_front_prefetch and (after_mla or (num_tokens == 6 and quant_mode == 1) or is_draft_n1)
    if after_mla and not use_front_prefetch:
        raise ValueError("Fused MLA/W4A requires retained WO_A prefetch")
    t_dim = num_tokens
    p32_elems = t_dim * P32_W
    p32_bytes = p32_elems * BF16_BYTES
    zb_stride = 2048
    region_bytes = TRACK_OWNERS * zb_stride
    part_floats = t_dim * TRACK_OWNERS * PART_STRIDE
    rms_off_floats = part_floats
    hin_off_floats = rms_off_floats + RMS_FLOATS
    p2_aivs = t_dim * P2_CHUNKS
    p32_full64 = p32_elems - p32_elems % FP32_LANES
    p32_tail = p32_elems - p32_full64

    @jit
    def _sum_p32_rows_t(rows, result):
        """Ordered FP32 accumulation across all WORLD_SIZE ranks for p32_elems BF16 elements."""
        with vf(mode="simd"):
            mask = reg.full_mask()
            for col in dsl_range(0, p32_full64, FP32_LANES, unroll=4):
                total = reg.vcast(
                    reg.vload_unpack(rows, col, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=mask
                )
                for peer in range_constexpr(1, WORLD_SIZE):
                    part = reg.vload_unpack(rows, peer * p32_elems + col, unpack_mode=reg.UnpackMode.B16_TO_B32)
                    total = reg.vadd(total, reg.vcast(part, dt.float32, mask=mask), mask=mask)
                reg.vstore_pack(
                    result,
                    col,
                    reg.vcast(total, dt.bfloat16, mask=mask, rounding=RoundingMode.RN),
                    mask,
                    pack_mode=reg.PackMode.B32_TO_B16,
                )
            if dsl.const_expr(p32_tail == 32):
                vl32 = reg.create_mask("vl32", elem_bits=32)
                total = reg.vcast(
                    reg.vload_unpack(rows, p32_full64, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=vl32
                )
                for peer in range_constexpr(1, WORLD_SIZE):
                    part = reg.vload_unpack(rows, peer * p32_elems + p32_full64, unpack_mode=reg.UnpackMode.B16_TO_B32)
                    total = reg.vadd(total, reg.vcast(part, dt.float32, mask=vl32), mask=vl32)
                reg.vstore_pack(
                    result,
                    p32_full64,
                    reg.vcast(total, dt.bfloat16, mask=vl32, rounding=RoundingMode.RN),
                    vl32,
                    pack_mode=reg.PackMode.B32_TO_B16,
                )
            reg.vmem_bar(mode="vst_vld")

    @jit
    def _quant_dual_group(y_f32, q_fp8, sf_u8, n_vec64: Constexpr[int]):
        with vf(mode="simd"):
            all32 = reg.full_mask()
            first, _ = reg.update_mask(32, elem_bits=32)
            idx = reg.varange(dt.uint32(0), dt.uint32)
            high = reg.vadds(
                reg.vbitwise_and(idx, reg.vdups(dt.uint32(31), dtype=dt.uint32), mask=all32),
                dt.uint32(32),
                mask=all32,
            )
            inv448 = reg.vdups(dt.float32(1.0 / 448.0), dtype=dt.float32)
            tiny = reg.vdups(dt.float32(1.0e-38), dtype=dt.float32)
            c_ceil = reg.vdups(dt.uint32(0x007FFFFF), dtype=dt.uint32)
            c_254 = reg.vdups(dt.uint32(254), dtype=dt.uint32)
            for j in dsl_range(n_vec64, unroll=2):
                val = reg.vload(y_f32, j * 64)
                mag = reg.vabs(val, mask=all32)
                lo_max = reg.vdup(reg.vreduce_max(mag, mask=first), mask=all32)
                hi_max = reg.vdup(reg.vreduce_max(reg.vgather_reg(mag, high), mask=first), mask=all32)
                peak = reg.vselect(lo_max, hi_max, cond_mask=first)
                su = reg.vreinterpret(reg.vmul(reg.vmax(peak, tiny, mask=all32), inv448, mask=all32), dt.uint32)
                code = reg.vmin(reg.vshr(reg.vadd(su, c_ceil, mask=all32), 23, mask=all32), c_254, mask=all32)
                inv = reg.vshl(reg.vsub(c_254, code, mask=all32), 23, mask=all32)
                z = reg.vmul(val, reg.vreinterpret(inv, dt.float32), mask=all32)
                q = reg.vcast(z, dt.float8_e4m3fn, mask=all32, saturate=True)
                reg.vstore_pack(q_fp8, j * 64, q, all32, pack_mode=reg.PackMode.B32_TO_B8)
                reg.vstore_first(sf_u8, j * 2, reg.vreinterpret_lanes(code, dt.uint8))
                reg.vstore_first(sf_u8, j * 2 + 1, reg.vreinterpret_lanes(reg.vgather_reg(code, high), dt.uint8))
            reg.vmem_bar(mode="vst_vld")

    @jit
    def _mx_quant_1024_bf16_fast(src_bf16, dst_fp8, dst_sf_u8):
        """64-lane dual-group CEIL MXFP8 quant of 1024 BF16 -> 1024 FP8 + 32 E8M0 (0 scalar loops, 0 PIPE.ALL)."""
        with vf(mode="simd"):
            all32 = reg.full_mask()
            first, _ = reg.update_mask(32, elem_bits=32)
            idx = reg.varange(dt.uint32(0), dt.uint32)
            high = reg.vadds(
                reg.vbitwise_and(idx, reg.vdups(dt.uint32(31), dtype=dt.uint32), mask=all32), dt.uint32(32), mask=all32
            )
            inv448 = reg.vdups(dt.float32(1.0 / 448.0), dtype=dt.float32)
            tiny = reg.vdups(dt.float32(1.0e-38), dtype=dt.float32)
            c_ceil = reg.vdups(dt.uint32(0x007FFFFF), dtype=dt.uint32)
            c_254 = reg.vdups(dt.uint32(254), dtype=dt.uint32)
            for j in dsl_range(16, unroll=4):
                val = reg.vcast(
                    reg.vload_unpack(src_bf16, j * 64, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=all32
                )
                mag = reg.vabs(val, mask=all32)
                lo_max = reg.vdup(reg.vreduce_max(mag, mask=first), mask=all32)
                hi_max = reg.vdup(reg.vreduce_max(reg.vgather_reg(mag, high), mask=first), mask=all32)
                peak = reg.vselect(lo_max, hi_max, cond_mask=first)
                su = reg.vreinterpret(reg.vmul(reg.vmax(peak, tiny, mask=all32), inv448, mask=all32), dt.uint32)
                code = reg.vmin(reg.vshr(reg.vadd(su, c_ceil, mask=all32), 23, mask=all32), c_254, mask=all32)
                inv = reg.vshl(reg.vsub(c_254, code, mask=all32), 23, mask=all32)
                q = reg.vcast(
                    reg.vmul(val, reg.vreinterpret(inv, dt.float32), mask=all32),
                    dt.float8_e4m3fn,
                    mask=all32,
                    reg_layout=dsl.RegLayout.ZERO,
                    saturate=True,
                )
                reg.vstore_pack(dst_fp8, j * 64, q, all32, pack_mode=reg.PackMode.B32_TO_B8)
                reg.vstore_first(dst_sf_u8, j * 2, reg.vreinterpret_lanes(code, dt.uint8))
                reg.vstore_first(dst_sf_u8, j * 2 + 1, reg.vreinterpret_lanes(reg.vgather_reg(code, high), dt.uint8))
            reg.vmem_bar(mode="vst_vld")

    @jit
    def _quant_woa_ep_ub(ep_bf_flat, q_fp8_flat, sf_u32):
        """Bit-exact CEIL MXFP8 quant of 6x32=192 BF16 (3x64-lane SIMD, 1 MX32 group/token, 0 PIPE.ALL)."""
        with vf(mode="simd"):
            all32 = reg.full_mask()
            first, _ = reg.update_mask(32, elem_bits=32)
            idx = reg.varange(dt.uint32(0), dt.uint32)
            high = reg.vadds(
                reg.vbitwise_and(idx, reg.vdups(dt.uint32(31), dtype=dt.uint32), mask=all32), dt.uint32(32), mask=all32
            )
            inv448 = reg.vdups(dt.float32(1.0 / 448.0), dtype=dt.float32)
            tiny = reg.vdups(dt.float32(1.0e-38), dtype=dt.float32)
            c_ceil = reg.vdups(dt.uint32(0x007FFFFF), dtype=dt.uint32)
            c_254 = reg.vdups(dt.uint32(254), dtype=dt.uint32)
            for j in dsl_range(3, unroll=3):
                val = reg.vcast(
                    reg.vload_unpack(ep_bf_flat, j * 64, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=all32
                )
                mag = reg.vabs(val, mask=all32)
                lo_max = reg.vdup(reg.vreduce_max(mag, mask=first), mask=all32)
                hi_max = reg.vdup(reg.vreduce_max(reg.vgather_reg(mag, high), mask=first), mask=all32)
                peak = reg.vselect(lo_max, hi_max, cond_mask=first)
                su = reg.vreinterpret(reg.vmul(reg.vmax(peak, tiny, mask=all32), inv448, mask=all32), dt.uint32)
                code = reg.vmin(reg.vshr(reg.vadd(su, c_ceil, mask=all32), 23, mask=all32), c_254, mask=all32)
                inv = reg.vshl(reg.vsub(c_254, code, mask=all32), 23, mask=all32)
                q = reg.vcast(
                    reg.vmul(val, reg.vreinterpret(inv, dt.float32), mask=all32),
                    dt.float8_e4m3fn,
                    mask=all32,
                    reg_layout=dsl.RegLayout.ZERO,
                    saturate=True,
                )
                reg.vstore_pack(q_fp8_flat, j * 64, q, all32, pack_mode=reg.PackMode.B32_TO_B8)
                reg.vstore_first(sf_u32, j * 2, code)
                reg.vstore_first(sf_u32, j * 2 + 1, reg.vgather_reg(code, high))
            reg.vmem_bar(mode="vst_vld")

    @jit
    def _inv_rope_2heads_and_quant_fast(o_gm, cos_gm, sin_gm, x_fp8_gm, x_sf_gm, aiv_id):
        saved_ir = get_ctrl()
        set_ctrl(saved_ir & ~FP4_CTRL_CLEAR_MASK)
        tok = aiv_id // 4
        hp = aiv_id - tok * 4
        if dsl.const_expr(n1_full):
            ir_ub = Buffer(MemLoc.UB, dt.uint8, make_layout((4096,)))
            o_ub = from_tensor(ir_ub, dt.bfloat16, make_layout((1024,)), offset=0)
            cos_ub = from_tensor(ir_ub, dt.float32, make_layout((64,)), offset=2048)
            sin_ub = from_tensor(ir_ub, dt.float32, make_layout((64,)), offset=2304)
            q_ub = from_tensor(ir_ub, dt.uint8, make_layout((1024,)), offset=2560)
            sf_ub = from_tensor(ir_ub, dt.uint8, make_layout((32,)), offset=3584)
        else:
            o_ub = Buffer(MemLoc.UB, dt.bfloat16, make_layout((1024,)))
            cos_ub = Buffer(MemLoc.UB, dt.float32, make_layout((64,)))
            sin_ub = Buffer(MemLoc.UB, dt.float32, make_layout((64,)))
            q_ub = Buffer(MemLoc.UB, dt.uint8, make_layout((1024,)))
            sf_ub = Buffer(MemLoc.UB, dt.uint8, make_layout((32,)))
        mem_copy(
            o_ub,
            from_tensor(o_gm, dt.bfloat16, make_layout((1024,)), offset=(tok * F_DIM + hp * 1024) * 2),
            options=copy_options(l2_cache_ctl=CACHE_READ),
        )
        mem_copy(
            cos_ub,
            from_tensor(cos_gm, dt.float32, make_layout((64,)), offset=tok * 64 * 4),
            options=copy_options(l2_cache_ctl=CACHE_READ),
        )
        mem_copy(
            sin_ub,
            from_tensor(sin_gm, dt.float32, make_layout((64,)), offset=tok * 64 * 4),
            options=copy_options(l2_cache_ctl=CACHE_READ),
        )
        vec_pipe_barrier(PIPE.ALL)
        with vf(mode="simd"):
            fm32 = reg.full_mask()
            iot = reg.varange(0, dt.uint32)
            even_idx = reg.vbitwise_and(iot, reg.vdups(dt.uint32(0xFFFFFFFE), dtype=dt.uint32), mask=fm32)
            odd_idx = reg.vbitwise_or(iot, reg.vdups(dt.uint32(1), dtype=dt.uint32), mask=fm32)
            is_even = reg.veqs(reg.vbitwise_and(iot, reg.vdups(dt.uint32(1), dtype=dt.uint32), mask=fm32), 0, mask=fm32)
            cv = reg.vgather_reg(reg.vload(cos_ub, 0), even_idx)
            sv = reg.vgather_reg(reg.vload(sin_ub, 0), even_idx)
            for h2 in dsl_range(2, unroll=2):
                off = h2 * HEAD_DIM + (HEAD_DIM - ROPE_DIM)
                tv = reg.vcast(
                    reg.vload_unpack(o_ub, off, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=fm32
                )
                ev = reg.vgather_reg(tv, even_idx)
                ov = reg.vgather_reg(tv, odd_idx)
                rot = reg.vselect(
                    reg.vadd(reg.vmul(ev, cv, mask=fm32), reg.vmul(ov, sv, mask=fm32), mask=fm32),
                    reg.vsub(reg.vmul(ov, cv, mask=fm32), reg.vmul(ev, sv, mask=fm32), mask=fm32),
                    cond_mask=is_even,
                )
                reg.vstore_pack(
                    o_ub,
                    off,
                    reg.vcast(rot, dt.bfloat16, mask=fm32, rounding=RoundingMode.RN),
                    fm32,
                    pack_mode=reg.PackMode.B32_TO_B16,
                )
            reg.vmem_bar(mode="vst_vld")
        _mx_quant_1024_bf16_fast(o_ub, q_ub, sf_ub)
        mem_copy(
            from_tensor(x_fp8_gm, dt.uint8, make_layout((1024,)), offset=tok * F_DIM + hp * 1024),
            q_ub,
            options=copy_options(l2_cache_ctl=CACHE_WRITE),
        )
        mem_copy(
            from_tensor(x_sf_gm, dt.uint8, make_layout((32,)), offset=tok * 128 + hp * 32),
            sf_ub,
            options=copy_options(l2_cache_ctl=CACHE_WRITE),
        )
        vec_pipe_barrier(PIPE.MTE3)
        set_ctrl(saved_ir)

    @jit
    def _w4a_parallel_exchange(window, peers, rank, peer, slot, epoch):
        # Parallel 1-AIV-per-peer P-Epoch ARRIVE publish + ARRIVE/next-DONE bypass poll (POLL_PAUSE_CYCLES=32).
        arrive = ARRIVE_OFFSET + slot * FLAG_ROW_BYTES
        release = DONE_OFFSET + ((slot + 1) & (NUM_SLOTS - 1)) * FLAG_ROW_BYTES
        vec_pipe_barrier(PIPE.ALL)
        addr = dt.int64(peers[peer]) + arrive + rank * CACHE_LINE_BYTES
        scalar.vec_store_bypass(_gm_view(addr, 1, dt.uint64).ptr(0), epoch)
        scalar.data_barrier(scope="gm")
        line = peer * CACHE_LINE_BYTES
        arr_p = from_tensor(window, dt.uint64, make_layout((1,)), offset=arrive + line).ptr(0)
        rel_p = from_tensor(window, dt.uint64, make_layout((1,)), offset=release + line).ptr(0)
        previous = dt.uint64(0)
        if epoch >= dt.uint64(NUM_SLOTS):
            previous = epoch - dt.uint64(NUM_SLOTS - 1)
        ready = dt.int32(0)
        while ready == 0:
            if scalar.load_bypass(arr_p) >= epoch and scalar.load_bypass(rel_p) >= previous:
                ready = dt.int32(1)
            else:
                until = get_system_cycle() + POLL_PAUSE_CYCLES
                while get_system_cycle() < until:
                    pass
        vec_pipe_barrier(PIPE.ALL)

    @jit
    def _w4a_parallel_done(peers, rank, peer, slot, epoch):
        done_off = DONE_OFFSET + slot * FLAG_ROW_BYTES
        addr = dt.int64(peers[peer]) + done_off + rank * CACHE_LINE_BYTES
        scalar.vec_store_bypass(_gm_view(addr, 1, dt.uint64).ptr(0), epoch)
        scalar.data_barrier(scope="gm")

    @jit
    def w4a_push32_mhc(
        o_gm,
        cos_gm,
        sin_gm,
        woa_gm,
        woa_sf_gm,
        wob_gm,
        wob_sf_gm,
        x_fp8_gm,
        x_sf_gm,
        mid_gm,
        m_fp8_gm,
        m_sf_gm,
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
        n1_gw=None,
        n1_text=None,
        n1_visual=None,
        n1_img=None,
        n1_a=None,
        n1_sa=None,
        n1_mult=1.0,
        n1_logits=None,
        n1_ids=None,
        n1_prob=None,
        n1_meta=None,
        n1_xfp4=None,
        n1_sxfp4=None,
        n1_gu_s=None,
        pre_a=None,
        pre_s=None,
    ):
        core = dt.int64(get_block_idx())
        sub = get_subblock_id()
        aiv_id = core * 2 + dt.int64(sub)
        rank = dt.int64(rank_id)

        s1_v2c = BlockSync("all_vec_to_cube", flag_id=sync_contract.W4A_S1_V2C)
        s3_v2c = BlockSync("all_vec_to_cube", flag_id=sync_contract.W4A_S3_V2C)
        s5_c = BlockSync("all_vec_to_vec", flag_id=sync_contract.W4A_S5_C)

        if dsl.const_expr(use_front_prefetch):
            lb1 = Buffer(MemLoc.L1, dt.float8_e4m3fn, make_layout((3072 if after_mla else F_DIM, 32)), data_format="nz")
            la1 = Buffer(MemLoc.L1, dt.float8_e4m3fn, make_layout((TILE_M, F_DIM)), data_format="nz")
            lb2 = Buffer(MemLoc.L1, dt.float8_e4m3fn, make_layout((O_LORA // 2, P32_W)), data_format="nz")
            lsb2 = Buffer(MemLoc.L1, dt.float8_e8m0, make_layout((32, P32_W)), data_format="nz")
            woa_kstep = 512
            l0a1 = RingBuffer(MemLoc.L0A, dt.float8_e4m3fn, make_layout((TILE_M, woa_kstep)), depth=2)
            l0b_shared = RingBuffer(MemLoc.L0B, dt.float8_e4m3fn, make_layout((P32_W, 128)), depth=2)
            if dsl.const_expr(n1_full):
                l0c2_n1 = Buffer(MemLoc.L0C, dt.float32, make_layout((TILE_M, P32_W)))
            else:
                l0c2_n1 = None
            ep_woa = RingBuffer(MemLoc.UB, dt.bfloat16, make_layout((TILE_M, 32)), depth=1)
            if is_aiv():
                if aiv_id < t_dim * 4:
                    _inv_rope_2heads_and_quant_fast(o_gm, cos_gm, sin_gm, x_fp8_gm, x_sf_gm, aiv_id)
                s1_v2c.arrive(PIPE.MTE3)
                if dsl.const_expr(n1_full):
                    woa_vub = Buffer(MemLoc.UB, dt.uint8, make_layout((2048,)))
                else:
                    woa_vub = None
                for owner in dsl_range(core, TRACK_OWNERS, resident_aic):
                    if sub == 0:
                        saved0 = get_ctrl()
                        set_ctrl(saved0 & ~FP4_CTRL_CLEAR_MASK)
                        if dsl.const_expr(n1_full):
                            q_ub = from_tensor(woa_vub, dt.uint8, make_layout((6, 32)), offset=0)
                            sf_ub = from_tensor(woa_vub, dt.uint32, make_layout((8,)), offset=256)
                        else:
                            q_ub = Buffer(MemLoc.UB, dt.uint8, make_layout((6, 32)))
                            sf_ub = Buffer(MemLoc.UB, dt.uint32, make_layout((8,)))
                        ep_woa_bf = ep_woa.next_read()
                        _quant_woa_ep_ub(
                            from_tensor(ep_woa_bf, dt.bfloat16, make_layout((TILE_M * 32,))),
                            from_tensor(q_ub, dt.uint8, make_layout((192,))),
                            sf_ub,
                        )
                        mem_copy(
                            m_fp8_gm[0:t_dim, owner * 32 : (owner + 1) * 32],
                            q_ub[0:t_dim, 0:32],
                            options=copy_options(l2_cache_ctl=CACHE_WRITE),
                        )
                        mem_copy(
                            from_tensor(mid_gm, dt.uint32, make_layout((8,)), offset=owner * 32),
                            sf_ub,
                            options=copy_options(l2_cache_ctl=CACHE_WRITE),
                        )
                        vec_pipe_barrier(PIPE.MTE3)
                        set_ctrl(saved0)
                    else:
                        _ = ep_woa.next_read()
                s2_v2v = BlockSync(
                    "all_vec_to_vec", flag_id=sync_contract.W4A_S2_V2V if n1_full else sync_contract.W4A_META
                )
                s2_v2v.arrive(PIPE.MTE3)
                s2_v2v.wait(PIPE.MTE2)
                if aiv_id == 0:
                    if dsl.const_expr(n1_full):
                        sf_src = from_tensor(woa_vub, dt.uint32, make_layout((256,)), offset=512)
                        sf_dst = from_tensor(woa_vub, dt.uint8, make_layout((t_dim, 32)), offset=1536)
                    else:
                        sf_src = Buffer(MemLoc.UB, dt.uint32, make_layout((256,)))
                        sf_dst = Buffer(MemLoc.UB, dt.uint8, make_layout((t_dim, 32)))
                    mem_copy(
                        sf_src,
                        from_tensor(mid_gm, dt.uint32, make_layout((256,)), offset=0),
                        options=copy_options(l2_cache_ctl=CACHE_READ),
                    )
                    vec_pipe_barrier(PIPE.ALL)
                    sf_dst_f = sf_dst.reshape(t_dim * 32)
                    with vf(mode="simd"):
                        vl32 = reg.create_mask("vl32", elem_bits=32)
                        base_idx = reg.vshl(reg.varange(dt.uint32(0), dt.uint32), 3, mask=vl32)
                        for tk in dsl_range(t_dim):
                            vals = reg.vgather(sf_src, reg.vadds(base_idx, dt.uint32(tk), mask=vl32), mask=vl32)
                            reg.vstore_pack(sf_dst_f, tk * 32, vals, vl32, pack_mode=reg.PackMode.B32_TO_B8)
                        reg.vmem_bar(mode="vst_vld")
                    mem_copy(m_sf_gm[0:t_dim, 0:32], sf_dst, options=copy_options(l2_cache_ctl=CACHE_WRITE))
                    vec_pipe_barrier(PIPE.MTE3)
                s3_v2c.arrive(PIPE.MTE3)
            lsa1 = Buffer(MemLoc.L1, dt.float8_e8m0, make_layout((128, TILE_M)), data_format="nz")
            if is_aic():
                if dsl.const_expr(after_mla):
                    set_mmad_direction("m")
                    set_fp32_mode()
                    enable_fp8()
                if dsl.const_expr(after_mla):
                    lsb1 = pre_s
                else:
                    lsb1 = Buffer(MemLoc.L1, dt.float8_e8m0, make_layout((128, 32)), data_format="nz")
                woa_steps = F_DIM // woa_kstep
                woa_mx = woa_kstep // 32
                if dsl.const_expr(n1_full):
                    l0c1 = from_tensor(l0c2_n1, dt.float32, make_layout((TILE_M, 32)))
                else:
                    l0c1 = Buffer(MemLoc.L0C, dt.float32, make_layout((TILE_M, 32)))
                s1_v2c.wait(PIPE.MTE2)
                mem_copy(la1, x_fp8_gm, options=copy_options(l2_cache_ctl=CACHE_READ))
                mem_copy(
                    lsa1.permute(1, 0),
                    x_sf_gm.view(dtype=dt.float8_e8m0),
                    options=copy_options(l2_cache_ctl=CACHE_READ),
                )
                for owner in dsl_range(core, TRACK_OWNERS, resident_aic):
                    if dsl.const_expr(after_mla and resident_aic < TRACK_OWNERS):
                        if owner >= resident_aic:
                            mem_copy(
                                pre_a,
                                tile_slice(woa_gm.reshape(F_DIM, O_LORA), (1024, 32), (0, owner)),
                                options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP),
                            )
                            extra_scale = (
                                woa_sf_gm.view(dtype=dt.float8_e8m0)
                                .reshape(64, O_LORA, 2)[0:64, owner * 32 : (owner + 1) * 32, 0:2]
                                .permute(0, 2, 1)
                                .flatten(0, 1)
                            )
                            mem_copy(lsb1, extra_scale, options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP))
                    if dsl.const_expr(after_mla):
                        wa_tile = tile_slice(woa_gm.reshape(F_DIM, O_LORA), (F_DIM, 32), (0, owner))
                        mem_copy(lb1, wa_tile[1024:4096, None], options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP))
                    else:
                        mem_copy(
                            lb1,
                            tile_slice(woa_gm.reshape(F_DIM, O_LORA), (F_DIM, 32), (0, owner)),
                            options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP),
                        )
                        sa_tile = (
                            woa_sf_gm.view(dtype=dt.float8_e8m0)
                            .reshape(64, O_LORA, 2)[0:64, owner * 32 : (owner + 1) * 32, 0:2]
                            .permute(0, 2, 1)
                            .flatten(0, 1)
                        )
                        mem_copy(lsb1, sa_tile, options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP))
                    acc1 = from_tensor(l0c1, dt.float32, make_layout((TILE_M, 32)))
                    for sk in dsl_range(woa_steps, unroll=4):
                        aa = l0a1.next_write()
                        bb = from_tensor(l0b_shared.next_write(), dt.float8_e4m3fn, make_layout((32, woa_kstep)))
                        mem_copy(
                            aa,
                            tile_slice(la1, (TILE_M, woa_kstep), (0, sk)),
                            options=copy_options(mx_scale=tile_slice(lsa1.permute(1, 0), (TILE_M, woa_mx), (0, sk))),
                        )
                        if dsl.const_expr(after_mla):
                            if sk < 2:
                                mem_copy(
                                    bb,
                                    tile_slice(pre_a, (woa_kstep, 32), (sk, 0)).permute(1, 0),
                                    options=copy_options(mx_scale=tile_slice(lsb1, (woa_mx, 32), (sk, 0))),
                                )
                            else:
                                mem_copy(
                                    bb,
                                    tile_slice(lb1, (woa_kstep, 32), (sk - 2, 0)).permute(1, 0),
                                    options=copy_options(mx_scale=tile_slice(lsb1, (woa_mx, 32), (sk, 0))),
                                )
                        else:
                            mem_copy(
                                bb,
                                tile_slice(lb1, (woa_kstep, 32), (sk, 0)).permute(1, 0),
                                options=copy_options(mx_scale=tile_slice(lsb1, (woa_mx, 32), (sk, 0))),
                            )
                        acc1 = dsl_matmul(
                            acc1,
                            aa,
                            bb,
                            init=(sk == 0),
                            mx_mode=True,
                            unit_flag=dt.int32(3 if sk == woa_steps - 1 else 2),
                        )
                    mem_copy(
                        ep_woa.next_write(),
                        from_tensor(l0c1, dt.float32, make_layout((TILE_M, 32))),
                        options=copy_options(unit_flag=3),
                    )
                    cube_pipe_barrier(PIPE.ALL)

            ep_ub = RingBuffer(MemLoc.UB, dt.bfloat16, make_layout((TILE_M, P32_W)), depth=1)

            if is_aic():
                if dsl.const_expr(after_mla):
                    set_mmad_direction("m")

                    set_fp32_mode()

                    enable_fp8()
                la2 = from_tensor(la1, dt.float8_e4m3fn, make_layout((TILE_M, O_LORA)), data_format="nz")
                if dsl.const_expr(n1_full):
                    lsa2 = from_tensor(lsa1, dt.float8_e8m0, make_layout((32, TILE_M)), offset=0, data_format="nz")
                    l0c2 = l0c2_n1
                else:
                    lsa2 = Buffer(MemLoc.L1, dt.float8_e8m0, make_layout((32, TILE_M)), data_format="nz")
                    l0a2 = RingBuffer(MemLoc.L0A, dt.float8_e4m3fn, make_layout((TILE_M, 128)), depth=2)
                    l0c2 = Buffer(MemLoc.L0C, dt.float32, make_layout((TILE_M, P32_W)))
                lb2_tail = from_tensor(lb1, dt.float8_e4m3fn, make_layout((O_LORA // 2, P32_W)), data_format="nz")
                s3_v2c.wait(PIPE.MTE2)
                mem_copy(la2, m_fp8_gm, options=copy_options(l2_cache_ctl=CACHE_READ))
                mem_copy(
                    lsa2.permute(1, 0),
                    m_sf_gm.view(dtype=dt.float8_e8m0),
                    options=copy_options(l2_cache_ctl=CACHE_READ),
                )
                for owner in dsl_range(core, TRACK_OWNERS, resident_aic):
                    mem_copy(
                        lb2,
                        tile_slice(wob_gm, (O_LORA // 2, P32_W), (0, owner)),
                        options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP),
                    )
                    sb_tile = (
                        wob_sf_gm.view(dtype=dt.float8_e8m0)[0:16, owner * P32_W : (owner + 1) * P32_W, 0:2]
                        .permute(0, 2, 1)
                        .flatten(0, 1)
                    )
                    mem_copy(lsb2, sb_tile, options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP))
                    mem_copy(
                        lb2_tail,
                        tile_slice(wob_gm, (O_LORA // 2, P32_W), (1, owner)),
                        options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP),
                    )
                    acc2 = from_tensor(l0c2, dt.float32, make_layout((TILE_M, P32_W)))
                    for sk in dsl_range(4, unroll=4):
                        if dsl.const_expr(n1_full):
                            aa, bb = (
                                from_tensor(l0a1.next_write(), dt.float8_e4m3fn, make_layout((TILE_M, 128))),
                                l0b_shared.next_write(),
                            )
                        else:
                            aa, bb = l0a2.next_write(), l0b_shared.next_write()
                        mem_copy(
                            aa,
                            tile_slice(la2, (TILE_M, 128), (0, sk)),
                            options=copy_options(mx_scale=tile_slice(lsa2.permute(1, 0), (TILE_M, 4), (0, sk))),
                        )
                        mem_copy(
                            bb,
                            tile_slice(lb2, (128, P32_W), (sk, 0)).permute(1, 0),
                            options=copy_options(mx_scale=tile_slice(lsb2, (4, P32_W), (sk, 0))),
                        )
                        acc2 = dsl_matmul(
                            acc2, aa, bb, init=(sk == 0), mx_mode=True, unit_flag=dt.int32(3 if sk == 7 else 2)
                        )
                    for kk in dsl_range(4, unroll=4):
                        sk = kk + 4
                        if dsl.const_expr(n1_full):
                            aa, bb = (
                                from_tensor(l0a1.next_write(), dt.float8_e4m3fn, make_layout((TILE_M, 128))),
                                l0b_shared.next_write(),
                            )
                        else:
                            aa, bb = l0a2.next_write(), l0b_shared.next_write()
                        mem_copy(
                            aa,
                            tile_slice(la2, (TILE_M, 128), (0, sk)),
                            options=copy_options(mx_scale=tile_slice(lsa2.permute(1, 0), (TILE_M, 4), (0, sk))),
                        )
                        mem_copy(
                            bb,
                            tile_slice(lb2_tail, (128, P32_W), (kk, 0)).permute(1, 0),
                            options=copy_options(mx_scale=tile_slice(lsb2, (4, P32_W), (sk, 0))),
                        )
                        acc2 = dsl_matmul(
                            acc2, aa, bb, init=(sk == 0), mx_mode=True, unit_flag=dt.int32(3 if sk == 7 else 2)
                        )
                    mem_copy(ep_ub.next_write(), acc2, options=copy_options(unit_flag=3))
                    cube_pipe_barrier(PIPE.ALL)
                if dsl.const_expr(n1_head):
                    # OPT-58 N1-Head v3 on W4A_FRONT_PREFETCH (+0 CUBE buf_id, +0 KB extra L1! Works with OPT-59 too!)
                    cube_sync_notify(PIPE.MTE1, PIPE.MTE2, 1)
                    cube_sync_wait(PIPE.MTE1, PIPE.MTE2, 1)
                    set_mmad_direction("n")
                    BlockSync("all_vec_to_cube", flag_id=sync_contract.W4A_N1_GATE_INPUT_READY).wait(PIPE.MTE2)
                    for owner in dsl_range(core, TRACK_OWNERS, resident_aic):
                        if dsl.const_expr(is_draft_n1):
                            # 32-AIC DSPARK_GATE (N=32 x 8 K-splits=640): 4x10KB = 40KB in la1 (64KB)! +0 buf_id!
                            sp_g = owner % 8
                            col_g = (owner // 8) * 32
                            for c_i in range_constexpr(4):
                                gw_sl = from_tensor(la1, dt.bfloat16, make_layout((32, 160)), offset=c_i * 10240)
                                mem_copy(
                                    gw_sl,
                                    n1_gw[col_g : col_g + 32, sp_g * 640 + c_i * 160 : sp_g * 640 + (c_i + 1) * 160],
                                    options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP),
                                )
                        elif dsl.const_expr(use_fast_gate):
                            # Eight 48-column tiles with four ordered K splits (1280 each).
                            sp_g = owner % 4
                            col_g = (owner // 4) * 48
                            for c_i in range_constexpr(2):
                                gw_sl = from_tensor(la1, dt.bfloat16, make_layout((48, 320)), offset=c_i * 30720)
                                mem_copy(
                                    gw_sl,
                                    n1_gw[col_g : col_g + 48, sp_g * 1280 + c_i * 320 : sp_g * 1280 + (c_i + 1) * 320],
                                    options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP),
                                )
                            for c_i in range_constexpr(2):
                                gw_sl = from_tensor(lb2, dt.bfloat16, make_layout((48, 320)), offset=c_i * 30720)
                                mem_copy(
                                    gw_sl,
                                    n1_gw[
                                        col_g : col_g + 48,
                                        sp_g * 1280 + 640 + c_i * 320 : sp_g * 1280 + 640 + (c_i + 1) * 320,
                                    ],
                                    options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP),
                                )
                        else:
                            # 32-AIC STD_GATE (N=96 x 8 K-splits=640): 2x30KB in la1 (60/64KB) + 2x30KB in lb2 (60/80KB)
                            sp_g = owner % 8
                            col_g = (owner // 8) * 96
                            for c_i in range_constexpr(2):
                                gw_sl = from_tensor(la1, dt.bfloat16, make_layout((96, 160)), offset=c_i * 30720)
                                mem_copy(
                                    gw_sl,
                                    n1_gw[col_g : col_g + 96, sp_g * 640 + c_i * 160 : sp_g * 640 + (c_i + 1) * 160],
                                    options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP),
                                )
                            for c_i in range_constexpr(2):
                                gw_sl = from_tensor(lb2, dt.bfloat16, make_layout((96, 160)), offset=c_i * 30720)
                                mem_copy(
                                    gw_sl,
                                    n1_gw[
                                        col_g : col_g + 96,
                                        sp_g * 640 + 320 + c_i * 160 : sp_g * 640 + 320 + (c_i + 1) * 160,
                                    ],
                                    options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP),
                                )
                        if dsl.const_expr(use_sh_early):
                            if owner < 24:
                                tid_s = owner // 4
                                ks_s = owner % 4
                                sw_n1 = from_tensor(lsb2, dt.float8_e8m0, make_layout((40, 96)), offset=0)
                                mem_copy(
                                    sw_n1,
                                    from_tensor(
                                        n1_sa,
                                        dt.float8_e8m0,
                                        make_layout((20, 96, 2)),
                                        offset=tid_s * H_DIM * 3 + ks_s * 40 * 96,
                                        data_format="nd",
                                    )
                                    .permute(0, 2, 1)
                                    .flatten(0, 1),
                                    options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP),
                                )
                                if dsl.const_expr(pre_a is None):
                                    wsh_n1 = from_tensor(lb1, dt.float8_e4m3fn, make_layout((96, 1280)), offset=0)
                                    mem_copy(
                                        from_tensor(wsh_n1, dt.uint8, make_layout((96 * 1280,)), data_format="nd"),
                                        from_tensor(
                                            n1_a,
                                            dt.uint8,
                                            make_layout((96 * 1280,)),
                                            offset=tid_s * 96 * H_DIM + ks_s * 96 * 1280,
                                        ),
                                        options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP),
                                    )
                                else:
                                    wsh_lo = from_tensor(lb1, dt.float8_e4m3fn, make_layout((96, 1024)), offset=0)
                                    wsh_hi = from_tensor(pre_a, dt.float8_e4m3fn, make_layout((96, 256)), offset=0)
                                    mem_copy(
                                        from_tensor(wsh_lo, dt.uint8, make_layout((96 * 1024,)), data_format="nd"),
                                        from_tensor(
                                            n1_a,
                                            dt.uint8,
                                            make_layout((96 * 1024,)),
                                            offset=tid_s * 96 * H_DIM + ks_s * 96 * 1280,
                                        ),
                                        options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP),
                                    )
                                    mem_copy(
                                        from_tensor(wsh_hi, dt.uint8, make_layout((96 * 256,)), data_format="nd"),
                                        from_tensor(
                                            n1_a,
                                            dt.uint8,
                                            make_layout((96 * 256,)),
                                            offset=tid_s * 96 * H_DIM + ks_s * 96 * 1280 + 96 * 1024,
                                        ),
                                        options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP),
                                    )
                        if dsl.const_expr(is_draft_n1):
                            sp_g = owner % 8
                            col_g = (owner // 8) * 32
                            aa_n1 = from_tensor(lb2, dt.bfloat16, make_layout((16, 640)), offset=0)
                            mem_copy(aa_n1[:t_dim, None], y_bf16_gm[None, sp_g * 640 : (sp_g + 1) * 640])
                            acc_g = from_tensor(l0c2, dt.float32, make_layout((16, 32)))
                            for k_i in dsl_range(4):
                                gw_sl = from_tensor(la1, dt.bfloat16, make_layout((32, 160)), offset=k_i * 10240)
                                ax_g = from_tensor(l0a1.next_write(), dt.bfloat16, make_layout((16, 160)))
                                bx_g = from_tensor(l0b_shared.next_write(), dt.bfloat16, make_layout((32, 160)))
                                mem_copy(ax_g, tile_slice(aa_n1, (16, 160), (0, k_i)))
                                mem_copy(bx_g, gw_sl)
                                dsl_matmul(acc_g, ax_g, bx_g, init=(k_i == 0), unit_flag=dt.int32(3 if k_i == 3 else 2))
                            mem_copy(
                                n1_logits[None, sp_g * 128 + col_g : sp_g * 128 + col_g + 32],
                                acc_g[:t_dim, None],
                                options=copy_options(unit_flag=3),
                            )
                        elif dsl.const_expr(use_fast_gate):
                            sp_g = owner % 4
                            col_g = (owner // 4) * 48
                            acc_g = from_tensor(l0c2, dt.float32, make_layout((16, 48)))
                            if dsl.const_expr(not use_sh_early):
                                aa_n1 = from_tensor(lb1, dt.bfloat16, make_layout((16, 1280)), offset=0)
                                mem_copy(aa_n1[:t_dim, None], y_bf16_gm[None, sp_g * 1280 : (sp_g + 1) * 1280])
                                for c_i in range_constexpr(2):
                                    gw_sl = from_tensor(la1, dt.bfloat16, make_layout((48, 320)), offset=c_i * 30720)
                                    for st in dsl_range(2):
                                        k_i = c_i * 2 + st
                                        ax_g = from_tensor(l0a1.next_write(), dt.bfloat16, make_layout((16, 160)))
                                        bx_g = from_tensor(l0b_shared.next_write(), dt.bfloat16, make_layout((48, 160)))
                                        mem_copy(ax_g, tile_slice(aa_n1, (16, 160), (0, k_i)))
                                        mem_copy(bx_g, tile_slice(gw_sl, (48, 160), (0, st)))
                                        dsl_matmul(acc_g, ax_g, bx_g, init=(k_i == 0), unit_flag=dt.int32(2))
                                for c_i in range_constexpr(2):
                                    gw_sl = from_tensor(lb2, dt.bfloat16, make_layout((48, 320)), offset=c_i * 30720)
                                    for st in dsl_range(2):
                                        k_i = 4 + c_i * 2 + st
                                        ax_g = from_tensor(l0a1.next_write(), dt.bfloat16, make_layout((16, 160)))
                                        bx_g = from_tensor(l0b_shared.next_write(), dt.bfloat16, make_layout((48, 160)))
                                        mem_copy(ax_g, tile_slice(aa_n1, (16, 160), (0, k_i)))
                                        mem_copy(bx_g, tile_slice(gw_sl, (48, 160), (0, st)))
                                        dsl_matmul(
                                            acc_g, ax_g, bx_g, init=False, unit_flag=dt.int32(3 if k_i == 7 else 2)
                                        )
                            else:
                                aa_n1 = from_tensor(lb2, dt.bfloat16, make_layout((16, 640)), offset=61440)
                                mem_copy(aa_n1[:t_dim, None], y_bf16_gm[None, sp_g * 1280 : sp_g * 1280 + 640])
                                for c_i in range_constexpr(2):
                                    gw_sl = from_tensor(la1, dt.bfloat16, make_layout((48, 320)), offset=c_i * 30720)
                                    for st in dsl_range(2):
                                        k_i = c_i * 2 + st
                                        ax_g = from_tensor(l0a1.next_write(), dt.bfloat16, make_layout((16, 160)))
                                        bx_g = from_tensor(l0b_shared.next_write(), dt.bfloat16, make_layout((48, 160)))
                                        mem_copy(ax_g, tile_slice(aa_n1, (16, 160), (0, k_i)))
                                        mem_copy(bx_g, tile_slice(gw_sl, (48, 160), (0, st)))
                                        dsl_matmul(acc_g, ax_g, bx_g, init=(k_i == 0), unit_flag=dt.int32(2))
                                cube_sync_notify(PIPE.MTE1, PIPE.MTE2, 1)
                                cube_sync_wait(PIPE.MTE1, PIPE.MTE2, 1)
                                mem_copy(aa_n1[:t_dim, None], y_bf16_gm[None, sp_g * 1280 + 640 : (sp_g + 1) * 1280])
                                for c_i in range_constexpr(2):
                                    gw_sl = from_tensor(lb2, dt.bfloat16, make_layout((48, 320)), offset=c_i * 30720)
                                    for st in dsl_range(2):
                                        k_i = c_i * 2 + st
                                        ax_g = from_tensor(l0a1.next_write(), dt.bfloat16, make_layout((16, 160)))
                                        bx_g = from_tensor(l0b_shared.next_write(), dt.bfloat16, make_layout((48, 160)))
                                        mem_copy(ax_g, tile_slice(aa_n1, (16, 160), (0, k_i)))
                                        mem_copy(bx_g, tile_slice(gw_sl, (48, 160), (0, st)))
                                        dsl_matmul(
                                            acc_g, ax_g, bx_g, init=False, unit_flag=dt.int32(3 if k_i == 3 else 2)
                                        )
                            mem_copy(
                                n1_logits[None, sp_g * 384 + col_g : sp_g * 384 + col_g + 48],
                                acc_g[:t_dim, None],
                                options=copy_options(unit_flag=3),
                            )
                        else:
                            sp_g = owner % 8
                            col_g = (owner // 8) * 96
                            aa_n1 = from_tensor(lb2, dt.bfloat16, make_layout((16, 640)), offset=61440)
                            mem_copy(aa_n1[:t_dim, None], y_bf16_gm[None, sp_g * 640 : (sp_g + 1) * 640])
                            acc_g = from_tensor(l0c2, dt.float32, make_layout((16, 96)))
                            for c_i in range_constexpr(2):
                                gw_sl = from_tensor(la1, dt.bfloat16, make_layout((96, 160)), offset=c_i * 30720)
                                for st in dsl_range(2):
                                    k_i = c_i * 2 + st
                                    ax_g = from_tensor(l0a1.next_write(), dt.bfloat16, make_layout((16, 80)))
                                    bx_g = from_tensor(l0b_shared.next_write(), dt.bfloat16, make_layout((96, 80)))
                                    mem_copy(ax_g, tile_slice(aa_n1, (16, 80), (0, k_i)))
                                    mem_copy(bx_g, tile_slice(gw_sl, (96, 80), (0, st)))
                                    dsl_matmul(acc_g, ax_g, bx_g, init=(k_i == 0), unit_flag=dt.int32(2))
                            for c_i in range_constexpr(2):
                                gw_sl = from_tensor(lb2, dt.bfloat16, make_layout((96, 160)), offset=c_i * 30720)
                                for st in dsl_range(2):
                                    k_i = 4 + c_i * 2 + st
                                    ax_g = from_tensor(l0a1.next_write(), dt.bfloat16, make_layout((16, 80)))
                                    bx_g = from_tensor(l0b_shared.next_write(), dt.bfloat16, make_layout((96, 80)))
                                    mem_copy(ax_g, tile_slice(aa_n1, (16, 80), (0, k_i)))
                                    mem_copy(bx_g, tile_slice(gw_sl, (96, 80), (0, st)))
                                    dsl_matmul(acc_g, ax_g, bx_g, init=False, unit_flag=dt.int32(3 if k_i == 7 else 2))
                            mem_copy(
                                n1_logits[None, sp_g * 384 + col_g : sp_g * 384 + col_g + 96],
                                acc_g[:t_dim, None],
                                options=copy_options(unit_flag=3),
                            )
                        cube_pipe_barrier(PIPE.ALL)
                    BlockSync("all_cube_to_vec", flag_id=sync_contract.W4A_N1_GATE_LOGITS).arrive(PIPE.FIXPIPE)
                    cube_sync_notify(PIPE.FIXPIPE, PIPE.M, 2)
                    cube_sync_wait(PIPE.FIXPIPE, PIPE.M, 2)
                    cube_sync_notify(PIPE.MTE1, PIPE.MTE2, 1)
                    cube_sync_wait(PIPE.MTE1, PIPE.MTE2, 1)
                    if dsl.const_expr(not use_sh_early):
                        if core < 24:
                            tid_s = core // 4
                            ks_s = core % 4
                            sw_n1 = from_tensor(lsb2, dt.float8_e8m0, make_layout((40, 96)), offset=0)
                            mem_copy(
                                sw_n1,
                                from_tensor(
                                    n1_sa,
                                    dt.float8_e8m0,
                                    make_layout((20, 96, 2)),
                                    offset=tid_s * H_DIM * 3 + ks_s * 40 * 96,
                                    data_format="nd",
                                )
                                .permute(0, 2, 1)
                                .flatten(0, 1),
                                options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP),
                            )
                            if dsl.const_expr(pre_a is None):
                                wsh_n1 = from_tensor(lb1, dt.float8_e4m3fn, make_layout((96, 1280)), offset=0)
                                mem_copy(
                                    from_tensor(wsh_n1, dt.uint8, make_layout((96 * 1280,)), data_format="nd"),
                                    from_tensor(
                                        n1_a,
                                        dt.uint8,
                                        make_layout((96 * 1280,)),
                                        offset=tid_s * 96 * H_DIM + ks_s * 96 * 1280,
                                    ),
                                    options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP),
                                )
                            else:
                                wsh_lo = from_tensor(lb1, dt.float8_e4m3fn, make_layout((96, 1024)), offset=0)
                                wsh_hi = from_tensor(pre_a, dt.float8_e4m3fn, make_layout((96, 256)), offset=0)
                                mem_copy(
                                    from_tensor(wsh_lo, dt.uint8, make_layout((96 * 1024,)), data_format="nd"),
                                    from_tensor(
                                        n1_a,
                                        dt.uint8,
                                        make_layout((96 * 1024,)),
                                        offset=tid_s * 96 * H_DIM + ks_s * 96 * 1280,
                                    ),
                                    options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP),
                                )
                                mem_copy(
                                    from_tensor(wsh_hi, dt.uint8, make_layout((96 * 256,)), data_format="nd"),
                                    from_tensor(
                                        n1_a,
                                        dt.uint8,
                                        make_layout((96 * 256,)),
                                        offset=tid_s * 96 * H_DIM + ks_s * 96 * 1280 + 96 * 1024,
                                    ),
                                    options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP),
                                )
                    BlockSync("all_vec_to_cube", flag_id=sync_contract.W4A_N1_SHARED_INPUT_READY).wait(PIPE.MTE2)
                    if core < 24:
                        tid_s = core // 4
                        ks_s = core % 4
                        a_s_n1 = from_tensor(la1, dt.float8_e4m3fn, make_layout((16, 1280)), offset=0, data_format="nz")
                        sa_n1 = from_tensor(
                            la1, dt.float8_e8m0, make_layout((40, 16)), offset=20480, data_format="nz"
                        ).permute(1, 0)
                        sw_n1 = from_tensor(lsb2, dt.float8_e8m0, make_layout((40, 96)), offset=0, data_format="nz")
                        mem_copy(a_s_n1[:t_dim, None], y_fp8_gm[:t_dim, ks_s * 1280 : (ks_s + 1) * 1280])
                        mem_copy(
                            sa_n1[:t_dim, None], y_sf_gm[:t_dim, ks_s * 40 : (ks_s + 1) * 40].view(dtype=dt.float8_e8m0)
                        )
                        cube_sync_notify(PIPE.MTE2, PIPE.MTE1, 1)
                        cube_sync_wait(PIPE.MTE2, PIPE.MTE1, 1)
                        acc_s = from_tensor(l0c2, dt.float32, make_layout((16, 96)))
                        if dsl.const_expr(pre_a is None):
                            wsh_n1 = from_tensor(lb1, dt.float8_e4m3fn, make_layout((96, 1280)), offset=0)
                            for sk in dsl_range(10):
                                ax_s = from_tensor(l0a1.next_write(), dt.float8_e4m3fn, make_layout((16, 128)))
                                bx_s = from_tensor(l0b_shared.next_write(), dt.float8_e4m3fn, make_layout((96, 128)))
                                mem_copy(
                                    ax_s,
                                    tile_slice(a_s_n1, (16, 128), (0, sk)),
                                    options=copy_options(mx_scale=tile_slice(sa_n1, (16, 4), (0, sk))),
                                )
                                mem_copy(
                                    bx_s,
                                    tile_slice(wsh_n1, (96, 128), (0, sk)),
                                    options=copy_options(mx_scale=tile_slice(sw_n1, (4, 96), (sk, 0))),
                                )
                                dsl_matmul(
                                    acc_s,
                                    ax_s,
                                    bx_s,
                                    init=(sk == 0),
                                    mx_mode=True,
                                    unit_flag=dt.int32(3 if sk == 9 else 2),
                                )
                        else:
                            wsh_lo = from_tensor(lb1, dt.float8_e4m3fn, make_layout((96, 1024)), offset=0)
                            wsh_hi = from_tensor(pre_a, dt.float8_e4m3fn, make_layout((96, 256)), offset=0)
                            for sk in dsl_range(8):
                                ax_s = from_tensor(l0a1.next_write(), dt.float8_e4m3fn, make_layout((16, 128)))
                                bx_s = from_tensor(l0b_shared.next_write(), dt.float8_e4m3fn, make_layout((96, 128)))
                                mem_copy(
                                    ax_s,
                                    tile_slice(a_s_n1, (16, 128), (0, sk)),
                                    options=copy_options(mx_scale=tile_slice(sa_n1, (16, 4), (0, sk))),
                                )
                                mem_copy(
                                    bx_s,
                                    tile_slice(wsh_lo, (96, 128), (0, sk)),
                                    options=copy_options(mx_scale=tile_slice(sw_n1, (4, 96), (sk, 0))),
                                )
                                dsl_matmul(acc_s, ax_s, bx_s, init=(sk == 0), mx_mode=True, unit_flag=dt.int32(2))
                            for kk in dsl_range(2):
                                sk = 8 + kk
                                ax_s = from_tensor(l0a1.next_write(), dt.float8_e4m3fn, make_layout((16, 128)))
                                bx_s = from_tensor(l0b_shared.next_write(), dt.float8_e4m3fn, make_layout((96, 128)))
                                mem_copy(
                                    ax_s,
                                    tile_slice(a_s_n1, (16, 128), (0, sk)),
                                    options=copy_options(mx_scale=tile_slice(sa_n1, (16, 4), (0, sk))),
                                )
                                mem_copy(
                                    bx_s,
                                    tile_slice(wsh_hi, (96, 128), (0, kk)),
                                    options=copy_options(mx_scale=tile_slice(sw_n1, (4, 96), (sk, 0))),
                                )
                                dsl_matmul(
                                    acc_s, ax_s, bx_s, init=False, mx_mode=True, unit_flag=dt.int32(3 if kk == 1 else 2)
                                )
                        mem_copy(
                            n1_gu_s[ks_s * t_dim : (ks_s + 1) * t_dim, tid_s * 96 : (tid_s + 1) * 96],
                            acc_s[:t_dim, None],
                            options=copy_options(unit_flag=3),
                        )
                    if dsl.const_expr(n1_full):
                        BlockSync("all_cube_to_vec", flag_id=sync_contract.W4A_SH13).arrive(PIPE.FIXPIPE)
                        cube_pipe_barrier(PIPE.ALL)
        else:
            # W4A v4 (inspired by deep_gemm v41f_wv_o_proj): WO_A L0C->UB direct quant!
            # Eliminates mid_gm HBM roundtrip AND full-chip s2_c2v BlockSync; 32 AIVs quantize 6x32=192 elems in-UB!
            ep_woa = RingBuffer(MemLoc.UB, dt.bfloat16, make_layout((TILE_M, 32)), depth=1)
            if is_aiv():
                if aiv_id < t_dim * 4:
                    _inv_rope_2heads_and_quant_fast(o_gm, cos_gm, sin_gm, x_fp8_gm, x_sf_gm, aiv_id)
                s1_v2c.arrive(PIPE.MTE3)
                if sub == 0:
                    saved0 = get_ctrl()
                    set_ctrl(saved0 & ~FP4_CTRL_CLEAR_MASK)
                    q_ub = Buffer(MemLoc.UB, dt.uint8, make_layout((6, 32)))
                    sf_ub = Buffer(MemLoc.UB, dt.uint32, make_layout((8,)))
                    ep_woa_bf = ep_woa.next_read()
                    _quant_woa_ep_ub(
                        from_tensor(ep_woa_bf, dt.bfloat16, make_layout((TILE_M * 32,))),
                        from_tensor(q_ub, dt.uint8, make_layout((192,))),
                        sf_ub,
                    )
                    mem_copy(
                        m_fp8_gm[0:t_dim, core * 32 : (core + 1) * 32],
                        q_ub[0:t_dim, 0:32],
                        options=copy_options(l2_cache_ctl=CACHE_WRITE),
                    )
                    mem_copy(
                        from_tensor(mid_gm, dt.uint32, make_layout((8,)), offset=core * 32),
                        sf_ub,
                        options=copy_options(l2_cache_ctl=CACHE_WRITE),
                    )
                    vec_pipe_barrier(PIPE.MTE3)
                    set_ctrl(saved0)
                else:
                    _ = ep_woa.next_read()
                s2_v2v = BlockSync("all_vec_to_vec", flag_id=sync_contract.W4A_S2_V2V)
                s2_v2v.arrive(PIPE.MTE3)
                s2_v2v.wait(PIPE.MTE2)
                if aiv_id == 0:
                    sf_src = Buffer(MemLoc.UB, dt.uint32, make_layout((256,)))
                    sf_dst = Buffer(MemLoc.UB, dt.uint8, make_layout((t_dim, 32)))
                    mem_copy(
                        sf_src,
                        from_tensor(mid_gm, dt.uint32, make_layout((256,)), offset=0),
                        options=copy_options(l2_cache_ctl=CACHE_READ),
                    )
                    vec_pipe_barrier(PIPE.ALL)
                    sf_dst_f = sf_dst.reshape(t_dim * 32)
                    with vf(mode="simd"):
                        vl32 = reg.create_mask("vl32", elem_bits=32)
                        base_idx = reg.vshl(reg.varange(dt.uint32(0), dt.uint32), 3, mask=vl32)
                        for tk in dsl_range(t_dim):
                            vals = reg.vgather(sf_src, reg.vadds(base_idx, dt.uint32(tk), mask=vl32), mask=vl32)
                            reg.vstore_pack(sf_dst_f, tk * 32, vals, vl32, pack_mode=reg.PackMode.B32_TO_B8)
                        reg.vmem_bar(mode="vst_vld")
                    mem_copy(m_sf_gm[0:t_dim, 0:32], sf_dst, options=copy_options(l2_cache_ctl=CACHE_WRITE))
                    vec_pipe_barrier(PIPE.MTE3)
                s3_v2c.arrive(PIPE.MTE3)
            if is_aic():
                la1 = Buffer(MemLoc.L1, dt.float8_e4m3fn, make_layout((TILE_M, F_DIM)), data_format="nz")
                lsa1 = Buffer(MemLoc.L1, dt.float8_e8m0, make_layout((128, TILE_M)), data_format="nz")
                lb1 = Buffer(MemLoc.L1, dt.float8_e4m3fn, make_layout((F_DIM, 32)), data_format="nz")
                lsb1 = Buffer(MemLoc.L1, dt.float8_e8m0, make_layout((128, 32)), data_format="nz")
                woa_kstep = 512
                woa_steps = F_DIM // woa_kstep
                woa_mx = woa_kstep // 32
                l0a1 = RingBuffer(MemLoc.L0A, dt.float8_e4m3fn, make_layout((TILE_M, woa_kstep)), depth=2)
                l0b1 = RingBuffer(MemLoc.L0B, dt.float8_e4m3fn, make_layout((32, woa_kstep)), depth=2)
                l0c1 = Buffer(MemLoc.L0C, dt.float32, make_layout((TILE_M, 32)))
                mem_copy(
                    lb1,
                    tile_slice(woa_gm.reshape(F_DIM, O_LORA), (F_DIM, 32), (0, core)),
                    options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP),
                )
                sa_tile = (
                    woa_sf_gm.view(dtype=dt.float8_e8m0)
                    .reshape(64, O_LORA, 2)[0:64, core * 32 : (core + 1) * 32, 0:2]
                    .permute(0, 2, 1)
                    .flatten(0, 1)
                )
                mem_copy(lsb1, sa_tile, options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP))
                s1_v2c.wait(PIPE.MTE2)
                mem_copy(la1, x_fp8_gm, options=copy_options(l2_cache_ctl=CACHE_READ))
                mem_copy(
                    lsa1.permute(1, 0),
                    x_sf_gm.view(dtype=dt.float8_e8m0),
                    options=copy_options(l2_cache_ctl=CACHE_READ),
                )
                acc1 = from_tensor(l0c1, dt.float32, make_layout((TILE_M, 32)))
                for sk in dsl_range(woa_steps, unroll=4):
                    aa, bb = l0a1.next_write(), l0b1.next_write()
                    mem_copy(
                        aa,
                        tile_slice(la1, (TILE_M, woa_kstep), (0, sk)),
                        options=copy_options(mx_scale=tile_slice(lsa1.permute(1, 0), (TILE_M, woa_mx), (0, sk))),
                    )
                    mem_copy(
                        bb,
                        tile_slice(lb1, (woa_kstep, 32), (sk, 0)).permute(1, 0),
                        options=copy_options(mx_scale=tile_slice(lsb1, (woa_mx, 32), (sk, 0))),
                    )
                    acc1 = dsl_matmul(
                        acc1, aa, bb, init=(sk == 0), mx_mode=True, unit_flag=dt.int32(3 if sk == woa_steps - 1 else 2)
                    )
                mem_copy(
                    ep_woa.next_write(),
                    from_tensor(l0c1, dt.float32, make_layout((TILE_M, 32))),
                    options=copy_options(unit_flag=3),
                )
                cube_pipe_barrier(PIPE.ALL)
            onchip_rewind()

            ep_ub = RingBuffer(MemLoc.UB, dt.bfloat16, make_layout((TILE_M, P32_W)), depth=1)

            if is_aic():
                la2 = Buffer(MemLoc.L1, dt.float8_e4m3fn, make_layout((TILE_M, O_LORA)), data_format="nz")
                lsa2 = Buffer(MemLoc.L1, dt.float8_e8m0, make_layout((32, TILE_M)), data_format="nz")
                lb2 = Buffer(MemLoc.L1, dt.float8_e4m3fn, make_layout((O_LORA, P32_W)), data_format="nz")
                lsb2 = Buffer(MemLoc.L1, dt.float8_e8m0, make_layout((32, P32_W)), data_format="nz")
                l0a2 = RingBuffer(MemLoc.L0A, dt.float8_e4m3fn, make_layout((TILE_M, 128)), depth=2)
                l0b2 = RingBuffer(MemLoc.L0B, dt.float8_e4m3fn, make_layout((P32_W, 128)), depth=2)
                l0c2 = Buffer(MemLoc.L0C, dt.float32, make_layout((TILE_M, P32_W)))
                mem_copy(
                    lb2,
                    tile_slice(wob_gm, (O_LORA, P32_W), (0, core)),
                    options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP),
                )
                sb_tile = (
                    wob_sf_gm.view(dtype=dt.float8_e8m0)[0:16, core * P32_W : (core + 1) * P32_W, 0:2]
                    .permute(0, 2, 1)
                    .flatten(0, 1)
                )
                mem_copy(lsb2, sb_tile, options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP))
                s3_v2c.wait(PIPE.MTE2)
                mem_copy(la2, m_fp8_gm, options=copy_options(l2_cache_ctl=CACHE_READ))
                mem_copy(
                    lsa2.permute(1, 0),
                    m_sf_gm.view(dtype=dt.float8_e8m0),
                    options=copy_options(l2_cache_ctl=CACHE_READ),
                )
                acc2 = from_tensor(l0c2, dt.float32, make_layout((TILE_M, P32_W)))
                for sk in dsl_range(8, unroll=4):
                    aa, bb = l0a2.next_write(), l0b2.next_write()
                    mem_copy(
                        aa,
                        tile_slice(la2, (TILE_M, 128), (0, sk)),
                        options=copy_options(mx_scale=tile_slice(lsa2.permute(1, 0), (TILE_M, 4), (0, sk))),
                    )
                    mem_copy(
                        bb,
                        tile_slice(lb2, (128, P32_W), (sk, 0)).permute(1, 0),
                        options=copy_options(mx_scale=tile_slice(lsb2, (4, P32_W), (sk, 0))),
                    )
                    acc2 = dsl_matmul(
                        acc2, aa, bb, init=(sk == 0), mx_mode=True, unit_flag=dt.int32(3 if sk == 7 else 2)
                    )
                mem_copy(ep_ub.next_write(), acc2, options=copy_options(unit_flag=3))
                if dsl.const_expr(n1_head):
                    wsh_pool = Buffer(MemLoc.L1, dt.float8_e4m3fn, make_layout((112, 1280)))
                    cube_sync_notify(PIPE.MTE1, PIPE.MTE2, 1)
                    cube_sync_wait(PIPE.MTE1, PIPE.MTE2, 1)
                    set_mmad_direction("n")
                    if dsl.const_expr(use_fast_gate):
                        sp_g = core % 4
                        col_g = (core // 4) * 48
                        for c_i in range_constexpr(10):
                            gw_sl = from_tensor(lb2, dt.bfloat16, make_layout((48, 128)), offset=c_i * 12288)
                            mem_copy(
                                gw_sl,
                                n1_gw[col_g : col_g + 48, sp_g * 1280 + c_i * 128 : sp_g * 1280 + (c_i + 1) * 128],
                                options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP),
                            )
                    else:
                        if core < 24:
                            sp_g = core % 8
                            col_g = (core // 8) * 128
                            for c_i in range_constexpr(5):
                                gw_sl = from_tensor(lb2, dt.bfloat16, make_layout((128, 128)), offset=c_i * 32768)
                                mem_copy(
                                    gw_sl,
                                    n1_gw[col_g : col_g + 128, sp_g * 640 + c_i * 128 : sp_g * 640 + (c_i + 1) * 128],
                                    options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP),
                                )
                    if core < 24:
                        tid_s = core // 4
                        ks_s = core % 4
                        sw_n1 = from_tensor(lsb2, dt.float8_e8m0, make_layout((40, 96)), offset=0)
                        wsh_n1 = from_tensor(wsh_pool, dt.float8_e4m3fn, make_layout((96, 1280)), offset=0)
                        mem_copy(
                            sw_n1,
                            from_tensor(
                                n1_sa,
                                dt.float8_e8m0,
                                make_layout((20, 96, 2)),
                                offset=tid_s * H_DIM * 3 + ks_s * 40 * 96,
                                data_format="nd",
                            )
                            .permute(0, 2, 1)
                            .flatten(0, 1),
                            options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP),
                        )
                        mem_copy(
                            from_tensor(wsh_n1, dt.uint8, make_layout((96 * 1280,)), data_format="nd"),
                            from_tensor(
                                n1_a, dt.uint8, make_layout((96 * 1280,)), offset=tid_s * 96 * H_DIM + ks_s * 96 * 1280
                            ),
                            options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP),
                        )
                    BlockSync("all_vec_to_cube", flag_id=sync_contract.W4A_N1_GATE_INPUT_READY).wait(PIPE.MTE2)
                    if dsl.const_expr(use_fast_gate):
                        sp_g = core % 4
                        col_g = (core // 4) * 48
                        aa_n1 = from_tensor(wsh_pool, dt.bfloat16, make_layout((16, 640)), offset=122880)
                        mem_copy(aa_n1[:t_dim, None], y_bf16_gm[None, sp_g * 1280 : sp_g * 1280 + 640])
                        acc_g = from_tensor(l0c2, dt.float32, make_layout((16, 48)))
                        for c_i in range_constexpr(5):
                            gw_sl = from_tensor(lb2, dt.bfloat16, make_layout((48, 128)), offset=c_i * 12288)
                            for st in dsl_range(2):
                                k_i = c_i * 2 + st
                                ax_g = from_tensor(l0a2.next_write(), dt.bfloat16, make_layout((16, 64)))
                                bx_g = from_tensor(l0b2.next_write(), dt.bfloat16, make_layout((48, 64)))
                                mem_copy(ax_g, tile_slice(aa_n1, (16, 64), (0, k_i)))
                                mem_copy(bx_g, tile_slice(gw_sl, (48, 64), (0, st)))
                                dsl_matmul(acc_g, ax_g, bx_g, init=(k_i == 0), unit_flag=dt.int32(2))
                        cube_sync_notify(PIPE.MTE1, PIPE.MTE2, 1)
                        cube_sync_wait(PIPE.MTE1, PIPE.MTE2, 1)
                        mem_copy(aa_n1[:t_dim, None], y_bf16_gm[None, sp_g * 1280 + 640 : (sp_g + 1) * 1280])
                        for c_i in range_constexpr(5):
                            gw_sl = from_tensor(lb2, dt.bfloat16, make_layout((48, 128)), offset=(5 + c_i) * 12288)
                            for st in dsl_range(2):
                                k_i = c_i * 2 + st
                                ax_g = from_tensor(l0a2.next_write(), dt.bfloat16, make_layout((16, 64)))
                                bx_g = from_tensor(l0b2.next_write(), dt.bfloat16, make_layout((48, 64)))
                                mem_copy(ax_g, tile_slice(aa_n1, (16, 64), (0, k_i)))
                                mem_copy(bx_g, tile_slice(gw_sl, (48, 64), (0, st)))
                                dsl_matmul(acc_g, ax_g, bx_g, init=False, unit_flag=dt.int32(3 if k_i == 9 else 2))
                        mem_copy(
                            n1_logits[None, sp_g * 384 + col_g : sp_g * 384 + col_g + 48],
                            acc_g[:t_dim, None],
                            options=copy_options(unit_flag=3),
                        )
                    else:
                        if core < 24:
                            sp_g = core % 8
                            col_g = (core // 8) * 128
                            aa_n1 = from_tensor(wsh_pool, dt.bfloat16, make_layout((16, 640)), offset=122880)
                            mem_copy(aa_n1[:t_dim, None], y_bf16_gm[None, sp_g * 640 : (sp_g + 1) * 640])
                            acc_g = from_tensor(l0c2, dt.float32, make_layout((16, 128)))
                            for c_i in range_constexpr(5):
                                gw_sl = from_tensor(lb2, dt.bfloat16, make_layout((128, 128)), offset=c_i * 32768)
                                for st in dsl_range(2):
                                    k_i = c_i * 2 + st
                                    ax_g = from_tensor(l0a2.next_write(), dt.bfloat16, make_layout((16, 64)))
                                    bx_g = from_tensor(l0b2.next_write(), dt.bfloat16, make_layout((128, 64)))
                                    mem_copy(ax_g, tile_slice(aa_n1, (16, 64), (0, k_i)))
                                    mem_copy(bx_g, tile_slice(gw_sl, (128, 64), (0, st)))
                                    dsl_matmul(
                                        acc_g, ax_g, bx_g, init=(k_i == 0), unit_flag=dt.int32(3 if k_i == 9 else 2)
                                    )
                            mem_copy(
                                n1_logits[None, sp_g * 384 + col_g : sp_g * 384 + col_g + 128],
                                acc_g[:t_dim, None],
                                options=copy_options(unit_flag=3),
                            )
                    BlockSync("all_cube_to_vec", flag_id=sync_contract.W4A_N1_GATE_LOGITS).arrive(PIPE.FIXPIPE)
                    cube_sync_notify(PIPE.FIXPIPE, PIPE.M, 2)
                    cube_sync_wait(PIPE.FIXPIPE, PIPE.M, 2)
                    cube_sync_notify(PIPE.MTE1, PIPE.MTE2, 1)
                    cube_sync_wait(PIPE.MTE1, PIPE.MTE2, 1)
                    BlockSync("all_vec_to_cube", flag_id=sync_contract.W4A_N1_SHARED_INPUT_READY).wait(PIPE.MTE2)
                    if core < 24:
                        tid_s = core // 4
                        ks_s = core % 4
                        a_s_n1 = from_tensor(wsh_pool, dt.float8_e4m3fn, make_layout((16, 1280)), offset=122880)
                        sa_n1 = from_tensor(
                            lb2, dt.float8_e8m0, make_layout((40, 16)), offset=0, data_format="nz"
                        ).permute(1, 0)
                        sw_n1 = from_tensor(lsb2, dt.float8_e8m0, make_layout((40, 96)), offset=0)
                        wsh_n1 = from_tensor(wsh_pool, dt.float8_e4m3fn, make_layout((96, 1280)), offset=0)
                        mem_copy(a_s_n1[:t_dim, None], y_fp8_gm[:t_dim, ks_s * 1280 : (ks_s + 1) * 1280])
                        mem_copy(
                            sa_n1[:t_dim, None], y_sf_gm[:t_dim, ks_s * 40 : (ks_s + 1) * 40].view(dtype=dt.float8_e8m0)
                        )
                        acc_s = from_tensor(l0c2, dt.float32, make_layout((16, 96)))
                        for sk in dsl_range(10):
                            ax_s = from_tensor(l0a2.next_write(), dt.float8_e4m3fn, make_layout((16, 128)))
                            bx_s = from_tensor(l0b2.next_write(), dt.float8_e4m3fn, make_layout((96, 128)))
                            mem_copy(
                                ax_s,
                                tile_slice(a_s_n1, (16, 128), (0, sk)),
                                options=copy_options(mx_scale=tile_slice(sa_n1, (16, 4), (0, sk))),
                            )
                            mem_copy(
                                bx_s,
                                tile_slice(wsh_n1, (96, 128), (0, sk)),
                                options=copy_options(mx_scale=tile_slice(sw_n1, (4, 96), (sk, 0))),
                            )
                            dsl_matmul(
                                acc_s, ax_s, bx_s, init=(sk == 0), mx_mode=True, unit_flag=dt.int32(3 if sk == 9 else 2)
                            )
                        mem_copy(
                            n1_gu_s[ks_s * t_dim : (ks_s + 1) * t_dim, tid_s * 96 : (tid_s + 1) * 96],
                            acc_s[:t_dim, None],
                            options=copy_options(unit_flag=3),
                        )
                    if dsl.const_expr(n1_full):
                        BlockSync("all_cube_to_vec", flag_id=sync_contract.W4A_SH13).arrive(PIPE.FIXPIPE)
                        cube_pipe_barrier(PIPE.ALL)
                        cube_sync_notify(PIPE.MTE1, PIPE.MTE2, 1)
                        cube_sync_wait(PIPE.MTE1, PIPE.MTE2, 1)

        if is_aiv():
            saved = get_ctrl()
            set_ctrl(saved & ~FP4_CTRL_CLEAR_MASK)

            # Window 1 (~4.5 us free while AIC executes WO-B matmul)
            epoch = scalar.load_bypass(_counter(window).ptr(0))
            slot = dt.int64(epoch) & (NUM_SLOTS - 1)
            if dsl.const_expr(n1_full):
                w4a_cold_ub = Buffer(MemLoc.UB, dt.uint8, make_layout((12288,)))
                peers = from_tensor(w4a_cold_ub, dt.uint64, make_layout((WORLD_SIZE,)), offset=0)
            else:
                w4a_cold_ub = None
                peers = Buffer(MemLoc.UB, dt.uint64, make_layout((WORLD_SIZE,)))
            mem_copy(from_tensor(peers, dt.uint32, make_layout((2 * WORLD_SIZE,))), _peer_table(window))
            _dma_to_scalar()

            rows = Buffer(MemLoc.UB, dt.bfloat16, make_layout((WORLD_SIZE * p32_elems + 64,)))
            _buf_raw = rows
            _buf = from_tensor(rows, dt.bfloat16, make_layout((p32_elems,)))

            nr_f32 = Buffer(MemLoc.UB, dt.float32, make_layout((R_DIM * t_dim * P32_W_PAD,)))
            h_in_raw = Buffer(MemLoc.UB, dt.float32, make_layout((t_dim * P32_W + 64,)))
            fn_raw = Buffer(MemLoc.UB, dt.float32, make_layout((R_DIM * OUT_C * P32_W + 64,)))
            if dsl.const_expr(n1_full):
                post_ub = from_tensor(w4a_cold_ub, dt.float32, make_layout((32,)), offset=64)
                pre_ub = from_tensor(w4a_cold_ub, dt.float32, make_layout((32,)), offset=192)
                gamma_raw = from_tensor(w4a_cold_ub, dt.bfloat16, make_layout((P32_W + 64,)), offset=320)
                sc_ub = from_tensor(w4a_cold_ub, dt.float32, make_layout((8,)), offset=768)
                bs_ub = from_tensor(w4a_cold_ub, dt.float32, make_layout((32,)), offset=832)
            else:
                post_ub = Buffer(MemLoc.UB, dt.float32, make_layout((32,)))
                pre_ub = Buffer(MemLoc.UB, dt.float32, make_layout((32,)))
                gamma_raw = Buffer(MemLoc.UB, dt.bfloat16, make_layout((P32_W + 64,)))
                sc_ub = Buffer(MemLoc.UB, dt.float32, make_layout((8,)))
                bs_ub = Buffer(MemLoc.UB, dt.float32, make_layout((32,)))

            # Publish and consume the same logical stripe on every TP rank.
            # No global arrival can be issued inside this owner loop.
            for owner in dsl_range(core, TRACK_OWNERS, resident_aic):
                c_off = owner * P32_W
                slice_off = owner * zb_stride
                if sub == 0:
                    res_raw = Buffer(MemLoc.UB, dt.bfloat16, make_layout((t_dim * R_DIM * P32_W + 64,)))
                    if dsl.const_expr(n1_full):
                        comb_ub = from_tensor(w4a_cold_ub, dt.float32, make_layout((t_dim * 16,)), offset=960)
                    else:
                        comb_ub = Buffer(MemLoc.UB, dt.float32, make_layout((t_dim * 16,)))
                    mem_copy(
                        from_tensor(res_raw, dt.bfloat16, make_layout((t_dim * R_DIM, P32_W))),
                        res_gm.reshape(t_dim * R_DIM, H_DIM)[0 : t_dim * R_DIM, c_off : c_off + P32_W],
                    )
                    mem_copy(comb_ub, from_tensor(comb_gm, dt.float32, make_layout((t_dim * 16,))))
                    mem_copy(
                        post_ub[0 : t_dim * R_DIM], from_tensor(post_gm, dt.float32, make_layout((t_dim * R_DIM,)))
                    )
                    mem_copy(pre_ub[0 : t_dim * R_DIM], from_tensor(pre_gm, dt.float32, make_layout((t_dim * R_DIM,))))
                    if dsl.const_expr(not use_p2_quant_path):
                        mem_copy(
                            from_tensor(gamma_raw, dt.bfloat16, make_layout((P32_W,))), gamma_gm[c_off : c_off + P32_W]
                        )
                    vec_pipe_barrier(PIPE.ALL)

                    with vf(mode="simd"):
                        fm = reg.full_mask()
                        vl32 = reg.create_mask("vl32", elem_bits=32)
                        z0 = reg.vdups(dt.float32(0.0), dtype=dt.float32)
                        for t in dsl_range(t_dim):
                            t_r = t * R_DIM * P32_W
                            r0_0 = reg.vcast(
                                reg.vload_unpack(res_raw, t_r + 0, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                dt.float32,
                                mask=fm,
                            )
                            r0_1 = reg.vcast(
                                reg.vload_unpack(res_raw, t_r + 64, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                dt.float32,
                                mask=fm,
                            )
                            r0_2 = reg.vcast(
                                reg.vload_unpack(res_raw, t_r + 128, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                dt.float32,
                                mask=vl32,
                            )
                            r1_0 = reg.vcast(
                                reg.vload_unpack(res_raw, t_r + P32_W + 0, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                dt.float32,
                                mask=fm,
                            )
                            r1_1 = reg.vcast(
                                reg.vload_unpack(res_raw, t_r + P32_W + 64, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                dt.float32,
                                mask=fm,
                            )
                            r1_2 = reg.vcast(
                                reg.vload_unpack(res_raw, t_r + P32_W + 128, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                dt.float32,
                                mask=vl32,
                            )
                            r2_0 = reg.vcast(
                                reg.vload_unpack(res_raw, t_r + 2 * P32_W + 0, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                dt.float32,
                                mask=fm,
                            )
                            r2_1 = reg.vcast(
                                reg.vload_unpack(res_raw, t_r + 2 * P32_W + 64, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                dt.float32,
                                mask=fm,
                            )
                            r2_2 = reg.vcast(
                                reg.vload_unpack(res_raw, t_r + 2 * P32_W + 128, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                dt.float32,
                                mask=vl32,
                            )
                            r3_0 = reg.vcast(
                                reg.vload_unpack(res_raw, t_r + 3 * P32_W + 0, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                dt.float32,
                                mask=fm,
                            )
                            r3_1 = reg.vcast(
                                reg.vload_unpack(res_raw, t_r + 3 * P32_W + 64, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                dt.float32,
                                mask=fm,
                            )
                            r3_2 = reg.vcast(
                                reg.vload_unpack(res_raw, t_r + 3 * P32_W + 128, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                dt.float32,
                                mask=vl32,
                            )
                            for r in dsl_range(R_DIM):
                                c0 = reg.vload_broadcast(comb_ub, t * 16 + r)
                                c1 = reg.vload_broadcast(comb_ub, t * 16 + 4 + r)
                                c2 = reg.vload_broadcast(comb_ub, t * 16 + 8 + r)
                                c3 = reg.vload_broadcast(comb_ub, t * 16 + 12 + r)
                                b0 = reg.vmula(
                                    reg.vmula(
                                        reg.vmula(reg.vmul(r0_0, c0, mask=fm), r1_0, c1, mask=fm), r2_0, c2, mask=fm
                                    ),
                                    r3_0,
                                    c3,
                                    mask=fm,
                                )
                                b1 = reg.vmula(
                                    reg.vmula(
                                        reg.vmula(reg.vmul(r0_1, c0, mask=fm), r1_1, c1, mask=fm), r2_1, c2, mask=fm
                                    ),
                                    r3_1,
                                    c3,
                                    mask=fm,
                                )
                                b2 = reg.vmula(
                                    reg.vmula(
                                        reg.vmula(reg.vmul(r0_2, c0, mask=vl32), r1_2, c1, mask=vl32),
                                        r2_2,
                                        c2,
                                        mask=vl32,
                                    ),
                                    r3_2,
                                    c3,
                                    mask=vl32,
                                )
                                b2 = reg.vselect(b2, z0, cond_mask=vl32)
                                nr_off = (r * t_dim + t) * P32_W_PAD
                                reg.vstore(nr_f32, nr_off + 0, b0, fm)
                                reg.vstore(nr_f32, nr_off + 64, b1, fm)
                                reg.vstore(nr_f32, nr_off + 128, b2, fm)
                        reg.vmem_bar(mode="vst_vld")

                    ep_bf = ep_ub.next_read()
                    ep_bf_flat = from_tensor(ep_bf, dt.bfloat16, make_layout((p32_elems,)))
                    mem_copy(
                        from_tensor(rows, dt.bfloat16, make_layout((p32_elems,)), offset=rank * p32_bytes), ep_bf_flat
                    )
                    ll_tok_s = (dt.uint64(0x5A3CE719) << 32) | (epoch & dt.uint64(0xFFFFFFFF))
                    loc_self = DATA_OFFSET + slot * SLOT_BYTES + rank * region_bytes + slice_off
                    mem_copy(
                        from_tensor(window, dt.bfloat16, make_layout((p32_elems,)), offset=loc_self),
                        ep_bf_flat,
                        options=copy_options(l2_cache_ctl=CACHE_WRITE),
                    )
                    for step in range_constexpr(1, WORLD_SIZE):
                        peer = rank ^ step
                        dst_addr = (
                            dt.int64(peers[peer]) + DATA_OFFSET + slot * SLOT_BYTES + rank * region_bytes + slice_off
                        )
                        mem_copy(
                            _gm_view(dst_addr, p32_elems, dt.bfloat16),
                            ep_bf_flat,
                            options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP),
                        )
                    vec_pipe_barrier(PIPE.MTE3)
                    vec_sync_notify(PIPE.MTE3, PIPE.S, 2)
                    vec_sync_wait(PIPE.MTE3, PIPE.S, 2)
                    scalar.vec_store_bypass(
                        from_tensor(window, dt.uint64, make_layout((1,)), offset=loc_self + p32_bytes).ptr(0), ll_tok_s
                    )
                    for step in range_constexpr(1, WORLD_SIZE):
                        peer = rank ^ step
                        dst_addr = (
                            dt.int64(peers[peer]) + DATA_OFFSET + slot * SLOT_BYTES + rank * region_bytes + slice_off
                        )
                        scalar.vec_store_bypass(_gm_view(dst_addr + p32_bytes, 1, dt.uint64).ptr(0), ll_tok_s)
                    scalar.data_barrier(scope="gm")
                else:
                    if aiv_id >= sink_start:
                        mem_copy(sc_ub[0:3], scale_gm[0:3])
                        mem_copy(bs_ub[0:OUT_C], base_gm[0:OUT_C])
                    res_raw1 = from_tensor(fn_raw, dt.bfloat16, make_layout((t_dim * R_DIM * P32_W + 64,)), offset=0)
                    comb_ub1 = from_tensor(fn_raw, dt.float32, make_layout((128,)), offset=8192)
                    mem_copy(
                        from_tensor(res_raw1, dt.bfloat16, make_layout((t_dim * R_DIM, P32_W))),
                        res_gm.reshape(t_dim * R_DIM, H_DIM)[0 : t_dim * R_DIM, c_off : c_off + P32_W],
                    )
                    mem_copy(comb_ub1[0 : t_dim * 16], comb_gm.reshape(t_dim * 16)[0 : t_dim * 16])
                    mem_copy(post_ub[0 : t_dim * R_DIM], post_gm.reshape(t_dim * R_DIM)[0 : t_dim * R_DIM])
                    vec_pipe_barrier(PIPE.ALL)
                    with vf(mode="simd"):
                        fm = reg.full_mask()
                        vl32 = reg.create_mask("vl32", elem_bits=32)
                        z0 = reg.vdups(dt.float32(0.0), dtype=dt.float32)
                        for t in dsl_range(t_dim):
                            t_r = t * R_DIM * P32_W
                            r0_0 = reg.vcast(
                                reg.vload_unpack(res_raw1, t_r + 0 * P32_W + 0, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                dt.float32,
                                mask=fm,
                            )
                            r0_1 = reg.vcast(
                                reg.vload_unpack(res_raw1, t_r + 0 * P32_W + 64, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                dt.float32,
                                mask=fm,
                            )
                            r0_2 = reg.vcast(
                                reg.vload_unpack(
                                    res_raw1, t_r + 0 * P32_W + 128, unpack_mode=reg.UnpackMode.B16_TO_B32
                                ),
                                dt.float32,
                                mask=vl32,
                            )
                            r1_0 = reg.vcast(
                                reg.vload_unpack(res_raw1, t_r + 1 * P32_W + 0, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                dt.float32,
                                mask=fm,
                            )
                            r1_1 = reg.vcast(
                                reg.vload_unpack(res_raw1, t_r + 1 * P32_W + 64, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                dt.float32,
                                mask=fm,
                            )
                            r1_2 = reg.vcast(
                                reg.vload_unpack(
                                    res_raw1, t_r + 1 * P32_W + 128, unpack_mode=reg.UnpackMode.B16_TO_B32
                                ),
                                dt.float32,
                                mask=vl32,
                            )
                            r2_0 = reg.vcast(
                                reg.vload_unpack(res_raw1, t_r + 2 * P32_W + 0, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                dt.float32,
                                mask=fm,
                            )
                            r2_1 = reg.vcast(
                                reg.vload_unpack(res_raw1, t_r + 2 * P32_W + 64, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                dt.float32,
                                mask=fm,
                            )
                            r2_2 = reg.vcast(
                                reg.vload_unpack(
                                    res_raw1, t_r + 2 * P32_W + 128, unpack_mode=reg.UnpackMode.B16_TO_B32
                                ),
                                dt.float32,
                                mask=vl32,
                            )
                            r3_0 = reg.vcast(
                                reg.vload_unpack(res_raw1, t_r + 3 * P32_W + 0, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                dt.float32,
                                mask=fm,
                            )
                            r3_1 = reg.vcast(
                                reg.vload_unpack(res_raw1, t_r + 3 * P32_W + 64, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                dt.float32,
                                mask=fm,
                            )
                            r3_2 = reg.vcast(
                                reg.vload_unpack(
                                    res_raw1, t_r + 3 * P32_W + 128, unpack_mode=reg.UnpackMode.B16_TO_B32
                                ),
                                dt.float32,
                                mask=vl32,
                            )
                            for r in dsl_range(R_DIM):
                                c0 = reg.vload_broadcast(comb_ub1, t * 16 + 0 + r)
                                c1 = reg.vload_broadcast(comb_ub1, t * 16 + 4 + r)
                                c2 = reg.vload_broadcast(comb_ub1, t * 16 + 8 + r)
                                c3 = reg.vload_broadcast(comb_ub1, t * 16 + 12 + r)
                                b0 = reg.vmula(
                                    reg.vmula(
                                        reg.vmula(reg.vmul(r0_0, c0, mask=fm), r1_0, c1, mask=fm), r2_0, c2, mask=fm
                                    ),
                                    r3_0,
                                    c3,
                                    mask=fm,
                                )
                                b1 = reg.vmula(
                                    reg.vmula(
                                        reg.vmula(reg.vmul(r0_1, c0, mask=fm), r1_1, c1, mask=fm), r2_1, c2, mask=fm
                                    ),
                                    r3_1,
                                    c3,
                                    mask=fm,
                                )
                                b2 = reg.vselect(
                                    reg.vmula(
                                        reg.vmula(
                                            reg.vmula(reg.vmul(r0_2, c0, mask=vl32), r1_2, c1, mask=vl32),
                                            r2_2,
                                            c2,
                                            mask=vl32,
                                        ),
                                        r3_2,
                                        c3,
                                        mask=vl32,
                                    ),
                                    z0,
                                    cond_mask=vl32,
                                )
                                nr_off = (r * t_dim + t) * P32_W_PAD
                                reg.vstore(nr_f32, nr_off + 0, b0, fm)
                                reg.vstore(nr_f32, nr_off + 64, b1, fm)
                                reg.vstore(nr_f32, nr_off + 128, b2, fm)
                        reg.vmem_bar(mode="vst_vld")

                ll_tok_r = (dt.uint64(0x5A3CE719) << 32) | (epoch & dt.uint64(0xFFFFFFFF))
                release = DONE_OFFSET + ((slot + 1) & (NUM_SLOTS - 1)) * FLAG_ROW_BYTES
                previous = dt.uint64(0)
                if epoch >= dt.uint64(NUM_SLOTS):
                    previous = epoch - dt.uint64(NUM_SLOTS - 1)
                if sub == 1:
                    w_eff = Buffer(MemLoc.UB, dt.float32, make_layout((t_dim * OUT_C * P32_W,)))
                    pl_aux = Buffer(MemLoc.UB, dt.float32, make_layout((t_dim * P32_W_PAD + t_dim * PART_STRIDE + 16,)))
                    u_nr_ub = from_tensor(pl_aux, dt.float32, make_layout((t_dim * P32_W_PAD,)), offset=0)
                    part_pl = from_tensor(
                        pl_aux, dt.float32, make_layout((t_dim * PART_STRIDE,)), offset=t_dim * P32_W_PAD * 4
                    )
                    ss_base_ub = from_tensor(
                        pl_aux, dt.float32, make_layout((8,)), offset=(t_dim * P32_W_PAD + t_dim * PART_STRIDE) * 4
                    )
                    p2_ub = from_tensor(
                        pl_aux, dt.float32, make_layout((8,)), offset=(t_dim * P32_W_PAD + t_dim * PART_STRIDE + 8) * 4
                    )
                    fn_all = from_tensor(fn_raw, dt.float32, make_layout((R_DIM * OUT_C, P32_W)))
                    for r in range(R_DIM):
                        src_fn = from_tensor(
                            fn_gm,
                            dt.float32,
                            make_layout((OUT_C, P32_W), stride=(K_MHC, 1)),
                            offset=(r * H_DIM + c_off) * 4,
                        )
                        mem_copy(
                            fn_all[r * OUT_C : (r + 1) * OUT_C, 0:P32_W],
                            src_fn,
                            options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP),
                        )
                    with vf(mode="simd"):
                        fm = reg.full_mask()
                        vl32 = reg.create_mask("vl32", elem_bits=32)
                        z0 = reg.vdups(dt.float32(0.0), dtype=dt.float32)
                        two = reg.vdups(dt.float32(2.0), dtype=dt.float32)
                        for t in dsl_range(t_dim):
                            p0 = reg.vload_broadcast(post_ub, t * 4 + 0)
                            p1 = reg.vload_broadcast(post_ub, t * 4 + 1)
                            p2 = reg.vload_broadcast(post_ub, t * 4 + 2)
                            p3 = reg.vload_broadcast(post_ub, t * 4 + 3)
                            p2_s = reg.vmula(
                                reg.vmula(reg.vmula(reg.vmul(p0, p0, mask=fm), p1, p1, mask=fm), p2, p2, mask=fm),
                                p3,
                                p3,
                                mask=fm,
                            )
                            reg.vstore_first(p2_ub, t, p2_s)
                            nr0, nr1, nr2, nr3 = (
                                (0 * t_dim + t) * P32_W_PAD,
                                (1 * t_dim + t) * P32_W_PAD,
                                (2 * t_dim + t) * P32_W_PAD,
                                (3 * t_dim + t) * P32_W_PAD,
                            )
                            a0_0, a0_1, a0_2 = (
                                reg.vload(nr_f32, nr0 + 0),
                                reg.vload(nr_f32, nr0 + 64),
                                reg.vload(nr_f32, nr0 + 128),
                            )
                            a1_0, a1_1, a1_2 = (
                                reg.vload(nr_f32, nr1 + 0),
                                reg.vload(nr_f32, nr1 + 64),
                                reg.vload(nr_f32, nr1 + 128),
                            )
                            a2_0, a2_1, a2_2 = (
                                reg.vload(nr_f32, nr2 + 0),
                                reg.vload(nr_f32, nr2 + 64),
                                reg.vload(nr_f32, nr2 + 128),
                            )
                            a3_0, a3_1, a3_2 = (
                                reg.vload(nr_f32, nr3 + 0),
                                reg.vload(nr_f32, nr3 + 64),
                                reg.vload(nr_f32, nr3 + 128),
                            )
                            ss_b = reg.vmula(
                                reg.vmula(reg.vmul(a0_0, a0_0, mask=fm), a0_1, a0_1, mask=fm), a0_2, a0_2, mask=fm
                            )
                            ss_b = reg.vmula(
                                reg.vmula(reg.vmula(ss_b, a1_0, a1_0, mask=fm), a1_1, a1_1, mask=fm),
                                a1_2,
                                a1_2,
                                mask=fm,
                            )
                            ss_b = reg.vmula(
                                reg.vmula(reg.vmula(ss_b, a2_0, a2_0, mask=fm), a2_1, a2_1, mask=fm),
                                a2_2,
                                a2_2,
                                mask=fm,
                            )
                            ss_b = reg.vmula(
                                reg.vmula(reg.vmula(ss_b, a3_0, a3_0, mask=fm), a3_1, a3_1, mask=fm),
                                a3_2,
                                a3_2,
                                mask=fm,
                            )
                            reg.vstore_first(ss_base_ub, t, reg.vreduce_sum(ss_b, mask=fm))
                            u0 = reg.vmul(
                                two,
                                reg.vmula(
                                    reg.vmula(
                                        reg.vmula(reg.vmul(a0_0, p0, mask=fm), a1_0, p1, mask=fm), a2_0, p2, mask=fm
                                    ),
                                    a3_0,
                                    p3,
                                    mask=fm,
                                ),
                                mask=fm,
                            )
                            u1 = reg.vmul(
                                two,
                                reg.vmula(
                                    reg.vmula(
                                        reg.vmula(reg.vmul(a0_1, p0, mask=fm), a1_1, p1, mask=fm), a2_1, p2, mask=fm
                                    ),
                                    a3_1,
                                    p3,
                                    mask=fm,
                                ),
                                mask=fm,
                            )
                            u2 = reg.vselect(
                                reg.vmul(
                                    two,
                                    reg.vmula(
                                        reg.vmula(
                                            reg.vmula(reg.vmul(a0_2, p0, mask=vl32), a1_2, p1, mask=vl32),
                                            a2_2,
                                            p2,
                                            mask=vl32,
                                        ),
                                        a3_2,
                                        p3,
                                        mask=vl32,
                                    ),
                                    mask=vl32,
                                ),
                                z0,
                                cond_mask=vl32,
                            )
                            uo = t * P32_W_PAD
                            reg.vstore(u_nr_ub, uo + 0, u0, fm)
                            reg.vstore(u_nr_ub, uo + 64, u1, fm)
                            reg.vstore(u_nr_ub, uo + 128, u2, fm)
                        reg.vmem_bar(mode="vst_vld")
                    vec_pipe_barrier(PIPE.ALL)
                    with vf(mode="simd"):
                        fm = reg.full_mask()
                        vl32 = reg.create_mask("vl32", elem_bits=32)
                        z0 = reg.vdups(dt.float32(0.0), dtype=dt.float32)
                        for o in dsl_range(OUT_C):
                            fo0, fo1, fo2, fo3 = (
                                (0 * OUT_C + o) * P32_W,
                                (1 * OUT_C + o) * P32_W,
                                (2 * OUT_C + o) * P32_W,
                                (3 * OUT_C + o) * P32_W,
                            )
                            f0_0, f0_1, f0_2 = (
                                reg.vload(fn_raw, fo0 + 0),
                                reg.vload(fn_raw, fo0 + 64),
                                reg.vselect(reg.vload(fn_raw, fo0 + 128), z0, cond_mask=vl32),
                            )
                            f1_0, f1_1, f1_2 = (
                                reg.vload(fn_raw, fo1 + 0),
                                reg.vload(fn_raw, fo1 + 64),
                                reg.vselect(reg.vload(fn_raw, fo1 + 128), z0, cond_mask=vl32),
                            )
                            f2_0, f2_1, f2_2 = (
                                reg.vload(fn_raw, fo2 + 0),
                                reg.vload(fn_raw, fo2 + 64),
                                reg.vselect(reg.vload(fn_raw, fo2 + 128), z0, cond_mask=vl32),
                            )
                            f3_0, f3_1, f3_2 = (
                                reg.vload(fn_raw, fo3 + 0),
                                reg.vload(fn_raw, fo3 + 64),
                                reg.vselect(reg.vload(fn_raw, fo3 + 128), z0, cond_mask=vl32),
                            )
                            for t in dsl_range(t_dim):
                                nr0, nr1, nr2, nr3 = (
                                    (0 * t_dim + t) * P32_W_PAD,
                                    (1 * t_dim + t) * P32_W_PAD,
                                    (2 * t_dim + t) * P32_W_PAD,
                                    (3 * t_dim + t) * P32_W_PAD,
                                )
                                acc = reg.vmula(
                                    reg.vmula(
                                        reg.vmul(reg.vload(nr_f32, nr0 + 0), f0_0, mask=fm),
                                        reg.vload(nr_f32, nr0 + 64),
                                        f0_1,
                                        mask=fm,
                                    ),
                                    reg.vload(nr_f32, nr0 + 128),
                                    f0_2,
                                    mask=fm,
                                )
                                acc = reg.vmula(
                                    reg.vmula(
                                        reg.vmula(acc, reg.vload(nr_f32, nr1 + 0), f1_0, mask=fm),
                                        reg.vload(nr_f32, nr1 + 64),
                                        f1_1,
                                        mask=fm,
                                    ),
                                    reg.vload(nr_f32, nr1 + 128),
                                    f1_2,
                                    mask=fm,
                                )
                                acc = reg.vmula(
                                    reg.vmula(
                                        reg.vmula(acc, reg.vload(nr_f32, nr2 + 0), f2_0, mask=fm),
                                        reg.vload(nr_f32, nr2 + 64),
                                        f2_1,
                                        mask=fm,
                                    ),
                                    reg.vload(nr_f32, nr2 + 128),
                                    f2_2,
                                    mask=fm,
                                )
                                acc = reg.vmula(
                                    reg.vmula(
                                        reg.vmula(acc, reg.vload(nr_f32, nr3 + 0), f3_0, mask=fm),
                                        reg.vload(nr_f32, nr3 + 64),
                                        f3_1,
                                        mask=fm,
                                    ),
                                    reg.vload(nr_f32, nr3 + 128),
                                    f3_2,
                                    mask=fm,
                                )
                                reg.vstore_first(part_pl, t * PART_STRIDE + o, reg.vreduce_sum(acc, mask=fm))
                                p0 = reg.vload_broadcast(post_ub, t * 4 + 0)
                                p1 = reg.vload_broadcast(post_ub, t * 4 + 1)
                                p2 = reg.vload_broadcast(post_ub, t * 4 + 2)
                                p3 = reg.vload_broadcast(post_ub, t * 4 + 3)
                                w0 = reg.vmula(
                                    reg.vmula(
                                        reg.vmula(reg.vmul(f0_0, p0, mask=fm), f1_0, p1, mask=fm), f2_0, p2, mask=fm
                                    ),
                                    f3_0,
                                    p3,
                                    mask=fm,
                                )
                                w1 = reg.vmula(
                                    reg.vmula(
                                        reg.vmula(reg.vmul(f0_1, p0, mask=fm), f1_1, p1, mask=fm), f2_1, p2, mask=fm
                                    ),
                                    f3_1,
                                    p3,
                                    mask=fm,
                                )
                                w2 = reg.vselect(
                                    reg.vmula(
                                        reg.vmula(
                                            reg.vmula(reg.vmul(f0_2, p0, mask=vl32), f1_2, p1, mask=vl32),
                                            f2_2,
                                            p2,
                                            mask=vl32,
                                        ),
                                        f3_2,
                                        p3,
                                        mask=vl32,
                                    ),
                                    z0,
                                    cond_mask=vl32,
                                )
                                we_off = (t * OUT_C + o) * P32_W
                                reg.vstore(w_eff, we_off + 0, w0, fm)
                                reg.vstore(w_eff, we_off + 64, w1, fm)
                                reg.vstore(w_eff, we_off + 128, w2, vl32)
                        reg.vmem_bar(mode="vst_vld")
                    _ = ep_ub.next_read()
                    for peer_i in range_constexpr(WORLD_SIZE):
                        loc_off = DATA_OFFSET + slot * SLOT_BYTES + peer_i * region_bytes + slice_off
                        ap = from_tensor(window, dt.uint64, make_layout((1,)), offset=loc_off + p32_bytes).ptr(0)
                        rdy = dt.int32(0)
                        while rdy == 0:
                            if scalar.load_bypass(ap) == ll_tok_r:
                                rdy = dt.int32(1)
                            else:
                                until = get_system_cycle() + POLL_PAUSE_CYCLES
                                while get_system_cycle() < until:
                                    pass
                        scalar.data_barrier()
                        vec_sync_notify(PIPE.S, PIPE.MTE2, 1)
                        vec_sync_wait(PIPE.S, PIPE.MTE2, 1)
                        mem_copy(
                            from_tensor(rows, dt.bfloat16, make_layout((p32_elems,)), offset=peer_i * p32_bytes),
                            from_tensor(window, dt.bfloat16, make_layout((p32_elems,)), offset=loc_off),
                            options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP),
                        )
                    vec_pipe_barrier(PIPE.ALL)
                    with vf(mode="simd"):
                        fm = reg.full_mask()
                        vl32 = reg.create_mask("vl32", elem_bits=32)
                        z0 = reg.vdups(dt.float32(0.0), dtype=dt.float32)
                        for t in dsl_range(t_dim):
                            t_x = t * P32_W
                            x0 = reg.vcast(
                                reg.vload_unpack(rows, t_x + 0, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                dt.float32,
                                mask=fm,
                            )
                            x1 = reg.vcast(
                                reg.vload_unpack(rows, t_x + 64, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                dt.float32,
                                mask=fm,
                            )
                            x2 = reg.vcast(
                                reg.vload_unpack(rows, t_x + 128, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                dt.float32,
                                mask=vl32,
                            )
                            for peer in range_constexpr(1, WORLD_SIZE):
                                p_off = peer * p32_elems + t_x
                                x0 = reg.vadd(
                                    x0,
                                    reg.vcast(
                                        reg.vload_unpack(rows, p_off + 0, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                        dt.float32,
                                        mask=fm,
                                    ),
                                    mask=fm,
                                )
                                x1 = reg.vadd(
                                    x1,
                                    reg.vcast(
                                        reg.vload_unpack(rows, p_off + 64, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                        dt.float32,
                                        mask=fm,
                                    ),
                                    mask=fm,
                                )
                                x2 = reg.vadd(
                                    x2,
                                    reg.vcast(
                                        reg.vload_unpack(rows, p_off + 128, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                        dt.float32,
                                        mask=vl32,
                                    ),
                                    mask=vl32,
                                )
                            x0 = reg.vcast(
                                reg.vcast(x0, dt.bfloat16, mask=fm, rounding=RoundingMode.RN), dt.float32, mask=fm
                            )
                            x1 = reg.vcast(
                                reg.vcast(x1, dt.bfloat16, mask=fm, rounding=RoundingMode.RN), dt.float32, mask=fm
                            )
                            x2 = reg.vselect(
                                reg.vcast(
                                    reg.vcast(x2, dt.bfloat16, mask=vl32, rounding=RoundingMode.RN),
                                    dt.float32,
                                    mask=vl32,
                                ),
                                z0,
                                cond_mask=vl32,
                            )
                            uo = t * P32_W_PAD
                            xu = reg.vmula(
                                reg.vmula(
                                    reg.vmul(x0, reg.vload(u_nr_ub, uo + 0), mask=fm),
                                    x1,
                                    reg.vload(u_nr_ub, uo + 64),
                                    mask=fm,
                                ),
                                x2,
                                reg.vload(u_nr_ub, uo + 128),
                                mask=fm,
                            )
                            xx = reg.vmula(reg.vmula(reg.vmul(x0, x0, mask=fm), x1, x1, mask=fm), x2, x2, mask=fm)
                            ss_tot = reg.vadd(
                                reg.vload_broadcast(ss_base_ub, t),
                                reg.vmula(
                                    reg.vreduce_sum(xu, mask=fm),
                                    reg.vreduce_sum(xx, mask=fm),
                                    reg.vload_broadcast(p2_ub, t),
                                    mask=fm,
                                ),
                                mask=fm,
                            )
                            reg.vstore_first(part_pl, t * PART_STRIDE + OUT_C, ss_tot)
                            for o in dsl_range(OUT_C):
                                we_off = (t * OUT_C + o) * P32_W
                                d = reg.vmula(
                                    reg.vmula(
                                        reg.vmul(x0, reg.vload(w_eff, we_off + 0), mask=fm),
                                        x1,
                                        reg.vload(w_eff, we_off + 64),
                                        mask=fm,
                                    ),
                                    x2,
                                    reg.vselect(reg.vload(w_eff, we_off + 128), z0, cond_mask=vl32),
                                    mask=fm,
                                )
                                reg.vstore_first(
                                    part_pl,
                                    t * PART_STRIDE + o,
                                    reg.vadd(
                                        reg.vload_broadcast(part_pl, t * PART_STRIDE + o),
                                        reg.vreduce_sum(d, mask=fm),
                                        mask=fm,
                                    ),
                                )
                        reg.vmem_bar(mode="vst_vld")
                    dst_hc_all = from_tensor(
                        mhc_scratch_gm,
                        dt.float32,
                        make_layout((t_dim, PART_STRIDE), stride=(TRACK_OWNERS * PART_STRIDE, 1)),
                        offset=(owner * PART_STRIDE) * 4,
                    )
                    mem_copy(dst_hc_all, from_tensor(part_pl, dt.float32, make_layout((t_dim, PART_STRIDE))))
                    vec_pipe_barrier(PIPE.MTE3)
                else:
                    for step in range_constexpr(1, WORLD_SIZE):
                        peer = rank ^ step
                        loc_off = DATA_OFFSET + slot * SLOT_BYTES + peer * region_bytes + slice_off
                        ap = from_tensor(window, dt.uint64, make_layout((1,)), offset=loc_off + p32_bytes).ptr(0)
                        rdy = dt.int32(0)
                        while rdy == 0:
                            if scalar.load_bypass(ap) == ll_tok_r:
                                rdy = dt.int32(1)
                            else:
                                until = get_system_cycle() + POLL_PAUSE_CYCLES
                                while get_system_cycle() < until:
                                    pass
                        scalar.data_barrier()
                        vec_sync_notify(PIPE.S, PIPE.MTE2, 1)
                        vec_sync_wait(PIPE.S, PIPE.MTE2, 1)
                        mem_copy(
                            from_tensor(rows, dt.bfloat16, make_layout((p32_elems,)), offset=peer * p32_bytes),
                            from_tensor(window, dt.bfloat16, make_layout((p32_elems,)), offset=loc_off),
                            options=copy_options(l2_cache_ctl=CACHE_NOTALLOC_KEEP),
                        )
                    if owner < WORLD_SIZE - 1:
                        peer_r = rank ^ (owner + 1)
                        rel_p = from_tensor(
                            window, dt.uint64, make_layout((1,)), offset=release + peer_r * CACHE_LINE_BYTES
                        ).ptr(0)
                        rdy = dt.int32(0)
                        while rdy == 0:
                            if scalar.load_bypass(rel_p) >= previous:
                                rdy = dt.int32(1)
                            else:
                                until = get_system_cycle() + POLL_PAUSE_CYCLES
                                while get_system_cycle() < until:
                                    pass
                    scalar.data_barrier()
                    vec_sync_notify(PIPE.S, PIPE.MTE2, 1)
                    vec_sync_wait(PIPE.S, PIPE.MTE2, 1)
                    vec_pipe_barrier(PIPE.ALL)
                    nr_bf_raw = Buffer(MemLoc.UB, dt.bfloat16, make_layout((t_dim * R_DIM * P32_W + 64,)))
                    if dsl.const_expr(n1_full):
                        rms_out_ub = from_tensor(w4a_cold_ub, dt.float32, make_layout((8,)), offset=1408)
                    else:
                        rms_out_ub = Buffer(MemLoc.UB, dt.float32, make_layout((8,)))
                    with vf(mode="simd"):
                        fm = reg.full_mask()
                        vl32 = reg.create_mask("vl32", elem_bits=32)
                        z0 = reg.vdups(dt.float32(0.0), dtype=dt.float32)
                        reg.vstore(rms_out_ub, 0, z0, reg.create_mask("vl8", elem_bits=32))
                        for t in dsl_range(t_dim):
                            t_x = t * P32_W
                            t_r = t * R_DIM * P32_W
                            x0 = reg.vcast(
                                reg.vload_unpack(rows, t_x + 0, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                dt.float32,
                                mask=fm,
                            )
                            x1 = reg.vcast(
                                reg.vload_unpack(rows, t_x + 64, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                dt.float32,
                                mask=fm,
                            )
                            x2 = reg.vcast(
                                reg.vload_unpack(rows, t_x + 128, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                dt.float32,
                                mask=vl32,
                            )
                            for peer in range_constexpr(1, WORLD_SIZE):
                                p_off = peer * p32_elems + t_x
                                x0 = reg.vadd(
                                    x0,
                                    reg.vcast(
                                        reg.vload_unpack(rows, p_off + 0, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                        dt.float32,
                                        mask=fm,
                                    ),
                                    mask=fm,
                                )
                                x1 = reg.vadd(
                                    x1,
                                    reg.vcast(
                                        reg.vload_unpack(rows, p_off + 64, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                        dt.float32,
                                        mask=fm,
                                    ),
                                    mask=fm,
                                )
                                x2 = reg.vadd(
                                    x2,
                                    reg.vcast(
                                        reg.vload_unpack(rows, p_off + 128, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                        dt.float32,
                                        mask=vl32,
                                    ),
                                    mask=vl32,
                                )
                            x0 = reg.vcast(
                                reg.vcast(x0, dt.bfloat16, mask=fm, rounding=RoundingMode.RN), dt.float32, mask=fm
                            )
                            x1 = reg.vcast(
                                reg.vcast(x1, dt.bfloat16, mask=fm, rounding=RoundingMode.RN), dt.float32, mask=fm
                            )
                            x2 = reg.vcast(
                                reg.vcast(x2, dt.bfloat16, mask=vl32, rounding=RoundingMode.RN), dt.float32, mask=vl32
                            )
                            h0, h1, h2 = z0, z0, z0
                            for r in dsl_range(R_DIM):
                                nr_off = (r * t_dim + t) * P32_W_PAD
                                po = reg.vload_broadcast(post_ub, t * 4 + r)
                                pr = reg.vload_broadcast(pre_ub, t * 4 + r)
                                y0 = reg.vmula(reg.vload(nr_f32, nr_off + 0), x0, po, mask=fm)
                                y1 = reg.vmula(reg.vload(nr_f32, nr_off + 64), x1, po, mask=fm)
                                y2 = reg.vselect(
                                    reg.vmula(reg.vload(nr_f32, nr_off + 128), x2, po, mask=vl32), z0, cond_mask=vl32
                                )
                                reg.vstore_pack(
                                    nr_bf_raw,
                                    t_r + r * P32_W + 0,
                                    reg.vcast(y0, dt.bfloat16, mask=fm, rounding=RoundingMode.RN),
                                    fm,
                                    pack_mode=reg.PackMode.B32_TO_B16,
                                )
                                reg.vstore_pack(
                                    nr_bf_raw,
                                    t_r + r * P32_W + 64,
                                    reg.vcast(y1, dt.bfloat16, mask=fm, rounding=RoundingMode.RN),
                                    fm,
                                    pack_mode=reg.PackMode.B32_TO_B16,
                                )
                                reg.vstore_pack(
                                    nr_bf_raw,
                                    t_r + r * P32_W + 128,
                                    reg.vcast(y2, dt.bfloat16, mask=vl32, rounding=RoundingMode.RN),
                                    vl32,
                                    pack_mode=reg.PackMode.B32_TO_B16,
                                )
                                h0 = reg.vmula(h0, y0, pr, mask=fm)
                                h1 = reg.vmula(h1, y1, pr, mask=fm)
                                h2 = reg.vmula(h2, y2, pr, mask=vl32)
                            h2 = reg.vselect(h2, z0, cond_mask=vl32)
                            reg.vstore(h_in_raw, t_x + 0, h0, fm)
                            reg.vstore(h_in_raw, t_x + 64, h1, fm)
                            reg.vstore(h_in_raw, t_x + 128, h2, vl32)
                            h_sq = reg.vmula(reg.vmula(reg.vmul(h0, h0, mask=fm), h1, h1, mask=fm), h2, h2, mask=fm)
                            reg.vstore_first(rms_out_ub, t, reg.vreduce_sum(h_sq, mask=fm))
                        reg.vmem_bar(mode="vst_vld")
                    mem_copy(
                        new_res_gm.reshape(t_dim * R_DIM, H_DIM)[0 : t_dim * R_DIM, c_off : c_off + P32_W],
                        from_tensor(nr_bf_raw, dt.bfloat16, make_layout((t_dim * R_DIM, P32_W))),
                    )
                    mem_copy(
                        from_tensor(
                            mhc_scratch_gm, dt.float32, make_layout((8,)), offset=(rms_off_floats + owner * 8) * 4
                        ),
                        rms_out_ub,
                    )
                    if dsl.const_expr(use_p2_quant_path):
                        dst_hin = from_tensor(
                            mhc_scratch_gm,
                            dt.float32,
                            make_layout((t_dim, P32_W), stride=(H_DIM, 1)),
                            offset=(hin_off_floats + c_off) * 4,
                        )
                        mem_copy(dst_hin, from_tensor(h_in_raw, dt.float32, make_layout((t_dim, P32_W))))
                    vec_pipe_barrier(PIPE.MTE3)
                vec_pipe_barrier(PIPE.ALL)

            # Phase 1: Hot UB sum -> new_res + h_in + rms_sq + 24-output matvec
            pass

            # Single merged barrier: UbMem window release + MegaMHC Phase 1->2
            s5_c.arrive(PIPE.MTE3)
            s5_c.wait(PIPE.MTE2)

            if sub == 1 and core > epoch_owner - (WORLD_SIZE - 1) and core <= epoch_owner:
                vec_pipe_barrier(PIPE.ALL)
                peer = rank ^ (epoch_owner + 1 - core)
                _w4a_parallel_done(peers, rank, peer, slot, epoch)
                if core == epoch_owner:
                    scalar.vec_store_bypass(_counter(window).ptr(0), epoch + dt.uint64(1))
                    scalar.data_barrier(scope="gm")

            if sub == 1 and aiv_id >= sink_start and aiv_id < sink_start + 6:
                pair_id = (aiv_id - sink_start) // 2
                tok0 = pair_id * 2
                if dsl.const_expr(n1_full):
                    p_pair = from_tensor(
                        w4a_cold_ub, dt.float32, make_layout((2 * TRACK_OWNERS * PART_STRIDE,)), offset=1536
                    )
                else:
                    p_pair = Buffer(MemLoc.UB, dt.float32, make_layout((2 * TRACK_OWNERS * PART_STRIDE,)))
                if dsl.const_expr(t_dim == 6):
                    mem_copy(
                        p_pair,
                        from_tensor(
                            mhc_scratch_gm,
                            dt.float32,
                            make_layout((2 * TRACK_OWNERS * PART_STRIDE,)),
                            offset=tok0 * TRACK_OWNERS * PART_STRIDE * 4,
                        ),
                    )
                else:
                    if pair_id < 2:
                        mem_copy(
                            p_pair,
                            from_tensor(
                                mhc_scratch_gm,
                                dt.float32,
                                make_layout((2 * TRACK_OWNERS * PART_STRIDE,)),
                                offset=tok0 * TRACK_OWNERS * PART_STRIDE * 4,
                            ),
                        )
                    else:
                        mem_copy(
                            p_pair[: TRACK_OWNERS * PART_STRIDE],
                            from_tensor(
                                mhc_scratch_gm,
                                dt.float32,
                                make_layout((TRACK_OWNERS * PART_STRIDE,)),
                                offset=4 * TRACK_OWNERS * PART_STRIDE * 4,
                            ),
                        )
                        mem_copy(
                            p_pair[TRACK_OWNERS * PART_STRIDE : 2 * TRACK_OWNERS * PART_STRIDE],
                            from_tensor(
                                mhc_scratch_gm,
                                dt.float32,
                                make_layout((TRACK_OWNERS * PART_STRIDE,)),
                                offset=4 * TRACK_OWNERS * PART_STRIDE * 4,
                            ),
                        )
                vec_pipe_barrier(PIPE.ALL)

                if dsl.const_expr(n1_full):
                    out_pre = from_tensor(w4a_cold_ub, dt.float32, make_layout((8,)), offset=9728)
                    out_post = from_tensor(w4a_cold_ub, dt.float32, make_layout((8,)), offset=9792)
                    out_comb = from_tensor(w4a_cold_ub, dt.float32, make_layout((32,)), offset=9856)
                else:
                    out_pre = Buffer(MemLoc.UB, dt.float32, make_layout((8,)))
                    out_post = Buffer(MemLoc.UB, dt.float32, make_layout((8,)))
                    out_comb = Buffer(MemLoc.UB, dt.float32, make_layout((32,)))

                with vf(mode="simd"):
                    fm = reg.full_mask()
                    vl32 = reg.create_mask("vl32", elem_bits=32)
                    vl8 = reg.create_mask("vl8", elem_bits=32)
                    iot = reg.varange(dt.uint32(0), dt.uint32)
                    s0 = reg.vload(p_pair, 0)
                    s1 = reg.vload(p_pair, TRACK_OWNERS * PART_STRIDE)
                    for kk in dsl_range(1, 16, unroll=4):
                        s0 = reg.vadd(s0, reg.vload(p_pair, kk * 64), mask=fm)
                        s1 = reg.vadd(s1, reg.vload(p_pair, TRACK_OWNERS * PART_STRIDE + kk * 64), mask=fm)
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
                        reg.vgather_reg(reg.vload(bs_ub, 0), iot_m32), reg.vmul(acc64, inv_hc, mask=fm), sc_vec, mask=fm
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
                        mv, reg.vadds(reg.vadd(q, reg.vgather_reg(q, c_s2), mask=vl32), hc_eps, mask=vl32), mask=vl32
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

                if dsl.const_expr(t_dim == 6):
                    mem_copy(from_tensor(new_pre_gm, dt.float32, make_layout((8,)), offset=pair_id * 32), out_pre)
                    mem_copy(from_tensor(new_post_gm, dt.float32, make_layout((8,)), offset=pair_id * 32), out_post)
                    mem_copy(from_tensor(new_comb_gm, dt.float32, make_layout((32,)), offset=pair_id * 128), out_comb)
                else:
                    if pair_id < 2:
                        mem_copy(from_tensor(new_pre_gm, dt.float32, make_layout((8,)), offset=pair_id * 32), out_pre)
                        mem_copy(from_tensor(new_post_gm, dt.float32, make_layout((8,)), offset=pair_id * 32), out_post)
                        mem_copy(
                            from_tensor(new_comb_gm, dt.float32, make_layout((32,)), offset=pair_id * 128), out_comb
                        )
                    else:
                        mem_copy(from_tensor(new_pre_gm, dt.float32, make_layout((4,)), offset=4 * 16), out_pre[:4])
                        mem_copy(from_tensor(new_post_gm, dt.float32, make_layout((4,)), offset=4 * 16), out_post[:4])
                        mem_copy(from_tensor(new_comb_gm, dt.float32, make_layout((16,)), offset=4 * 64), out_comb[:16])
                vec_pipe_barrier(PIPE.MTE3)

            if dsl.const_expr(not use_p2_quant_path):
                if sub == 0:
                    c_off = core * P32_W
                    rms_all = from_tensor(fn_raw, dt.float32, make_layout((TRACK_OWNERS * 8,)), offset=0)
                    mem_copy(
                        rms_all,
                        from_tensor(
                            mhc_scratch_gm, dt.float32, make_layout((TRACK_OWNERS * 8,)), offset=rms_off_floats * 4
                        ),
                    )
                    vec_pipe_barrier(PIPE.ALL)
                    y_bf_raw = from_tensor(fn_raw, dt.bfloat16, make_layout((t_dim * P32_W + 64,)), offset=1024)
                    inv_rms_ub = from_tensor(fn_raw, dt.float32, make_layout((8,)), offset=4096)
                    with vf(mode="simd"):
                        fm = reg.full_mask()
                        vl32 = reg.create_mask("vl32", elem_bits=32)
                        vl16 = reg.create_mask("vl16", elem_bits=32)
                        vl8 = reg.create_mask("vl8", elem_bits=32)
                        iot = reg.varange(dt.uint32(0), dt.uint32)
                        acc64 = reg.vadd(
                            reg.vadd(reg.vload(rms_all, 0), reg.vload(rms_all, 64), mask=fm),
                            reg.vadd(reg.vload(rms_all, 128), reg.vload(rms_all, 192), mask=fm),
                            mask=fm,
                        )
                        v32 = reg.vadd(
                            acc64, reg.vgather_reg(acc64, reg.vadds(iot, dt.uint32(32), mask=vl32)), mask=vl32
                        )
                        v16 = reg.vadd(v32, reg.vgather_reg(v32, reg.vadds(iot, dt.uint32(16), mask=vl16)), mask=vl16)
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
                        g0 = reg.vcast(
                            reg.vload_unpack(gamma_raw, 0, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=fm
                        )
                        g1 = reg.vcast(
                            reg.vload_unpack(gamma_raw, 64, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=fm
                        )
                        g2 = reg.vcast(
                            reg.vload_unpack(gamma_raw, 128, unpack_mode=reg.UnpackMode.B16_TO_B32),
                            dt.float32,
                            mask=vl32,
                        )
                        for t in dsl_range(t_dim):
                            ir = reg.vload_broadcast(inv_rms_ub, t)
                            off = t * P32_W
                            reg.vstore_pack(
                                y_bf_raw,
                                off + 0,
                                reg.vcast(
                                    reg.vmul(reg.vmul(reg.vload(h_in_raw, off + 0), ir, mask=fm), g0, mask=fm),
                                    dt.bfloat16,
                                    mask=fm,
                                    rounding=RoundingMode.RN,
                                ),
                                fm,
                                pack_mode=reg.PackMode.B32_TO_B16,
                            )
                            reg.vstore_pack(
                                y_bf_raw,
                                off + 64,
                                reg.vcast(
                                    reg.vmul(reg.vmul(reg.vload(h_in_raw, off + 64), ir, mask=fm), g1, mask=fm),
                                    dt.bfloat16,
                                    mask=fm,
                                    rounding=RoundingMode.RN,
                                ),
                                fm,
                                pack_mode=reg.PackMode.B32_TO_B16,
                            )
                            reg.vstore_pack(
                                y_bf_raw,
                                off + 128,
                                reg.vcast(
                                    reg.vmul(reg.vmul(reg.vload(h_in_raw, off + 128), ir, mask=vl32), g2, mask=vl32),
                                    dt.bfloat16,
                                    mask=vl32,
                                    rounding=RoundingMode.RN,
                                ),
                                vl32,
                                pack_mode=reg.PackMode.B32_TO_B16,
                            )
                        reg.vmem_bar(mode="vst_vld")
                    mem_copy(
                        y_bf16_gm[0:t_dim, c_off : c_off + P32_W],
                        from_tensor(y_bf_raw, dt.bfloat16, make_layout((t_dim, P32_W))),
                    )
                    vec_pipe_barrier(PIPE.MTE3)
            else:
                if aiv_id < p2_aivs:
                    tok2 = aiv_id // P2_CHUNKS
                    chk2 = aiv_id - tok2 * P2_CHUNKS
                    c2_off = chk2 * P2_W
                    # Alias dead 60 KB fn_raw to stay within 32 VEC buf_id capacity.
                    rms_all = from_tensor(fn_raw, dt.float32, make_layout((TRACK_OWNERS * 8,)), offset=0)
                    h_row = from_tensor(fn_raw, dt.float32, make_layout((P2_W,)), offset=1024)
                    g_row = from_tensor(fn_raw, dt.bfloat16, make_layout((P2_W,)), offset=5120)
                    mem_copy(
                        rms_all,
                        from_tensor(
                            mhc_scratch_gm, dt.float32, make_layout((TRACK_OWNERS * 8,)), offset=rms_off_floats * 4
                        ),
                    )
                    mem_copy(
                        h_row,
                        from_tensor(
                            mhc_scratch_gm,
                            dt.float32,
                            make_layout((P2_W,)),
                            offset=(hin_off_floats + tok2 * H_DIM + c2_off) * 4,
                        ),
                    )
                    mem_copy(g_row, gamma_gm[c2_off : c2_off + P2_W])
                    vec_pipe_barrier(PIPE.ALL)
                    y_bf_row = from_tensor(fn_raw, dt.bfloat16, make_layout((P2_W,)), offset=7168)
                    y_f32_row = from_tensor(fn_raw, dt.float32, make_layout((P2_W,)), offset=9216)
                    inv_rms_ub = from_tensor(fn_raw, dt.float32, make_layout((8,)), offset=13312)
                    with vf(mode="simd"):
                        fm = reg.full_mask()
                        vl32 = reg.create_mask("vl32", elem_bits=32)
                        vl16 = reg.create_mask("vl16", elem_bits=32)
                        vl8 = reg.create_mask("vl8", elem_bits=32)
                        iot = reg.varange(dt.uint32(0), dt.uint32)
                        acc64 = reg.vadd(
                            reg.vadd(reg.vload(rms_all, 0), reg.vload(rms_all, 64), mask=fm),
                            reg.vadd(reg.vload(rms_all, 128), reg.vload(rms_all, 192), mask=fm),
                            mask=fm,
                        )
                        v32 = reg.vadd(
                            acc64, reg.vgather_reg(acc64, reg.vadds(iot, dt.uint32(32), mask=vl32)), mask=vl32
                        )
                        v16 = reg.vadd(v32, reg.vgather_reg(v32, reg.vadds(iot, dt.uint32(16), mask=vl16)), mask=vl16)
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
                        ir = reg.vload_broadcast(inv_rms_ub, tok2)
                        for v in dsl_range(16, unroll=2):
                            off = v * 64
                            gv = reg.vcast(
                                reg.vload_unpack(g_row, off, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=fm
                            )
                            hv = reg.vmul(reg.vmul(reg.vload(h_row, off), ir, mask=fm), gv, mask=fm)
                            bfv = reg.vcast(hv, dt.bfloat16, mask=fm, rounding=RoundingMode.RN)
                            reg.vstore_pack(y_bf_row, off, bfv, fm, pack_mode=reg.PackMode.B32_TO_B16)
                            reg.vstore(y_f32_row, off, reg.vcast(bfv, dt.float32, mask=fm), fm)
                        reg.vmem_bar(mode="vst_vld")
                    mem_copy(y_bf16_gm[tok2 : tok2 + 1, c2_off : c2_off + P2_W].reshape(P2_W), y_bf_row)
                    if dsl.const_expr(not n1_head):
                        q_row = from_tensor(fn_raw, dt.float8_e4m3fn, make_layout((P2_W,)), offset=13344)
                        sf_row = from_tensor(fn_raw, dt.uint8, make_layout((32,)), offset=14368)
                        _quant_dual_group(y_f32_row, q_row, sf_row, 16)
                        mem_copy(y_fp8_gm[tok2 : tok2 + 1, c2_off : c2_off + P2_W].reshape(P2_W), q_row)
                        mem_copy(
                            from_tensor(y_sf_gm, dt.uint8, make_layout((32,)), offset=tok2 * (H_DIM // 32) + chk2 * 32),
                            sf_row,
                        )
                        vec_pipe_barrier(PIPE.MTE3)
                if dsl.const_expr(n1_head):
                    if aiv_id >= 30 and aiv_id < 30 + t_dim:
                        row_g = aiv_id - 30
                        cb_n1 = from_tensor(
                            fn_raw, dt.float32, make_layout((128 if is_draft_n1 else 384,)), offset=12288
                        )
                        if scalar.load_bypass(n1_img.ptr(row_g)) != 0:
                            mem_copy(cb_n1, n1_visual)
                        else:
                            mem_copy(cb_n1, n1_text)
                    BlockSync("all_vec_to_cube", flag_id=sync_contract.W4A_N1_GATE_INPUT_READY).arrive(PIPE.MTE3)
                    if aiv_id < p2_aivs:
                        tok2 = aiv_id // P2_CHUNKS
                        chk2 = aiv_id - tok2 * P2_CHUNKS
                        c2_off = chk2 * P2_W
                        y_f32_row = from_tensor(fn_raw, dt.float32, make_layout((P2_W,)), offset=9216)
                        q_row = from_tensor(fn_raw, dt.float8_e4m3fn, make_layout((P2_W,)), offset=13344)
                        sf_row = from_tensor(fn_raw, dt.uint8, make_layout((32,)), offset=14368)
                        if dsl.const_expr(is_draft_n1):
                            set_ctrl(saved & ~((1 << 60) | (1 << 48)))
                            with vf(mode="simd"):
                                m32 = reg.full_mask()
                                vl32 = reg.create_mask("vl32", elem_bits=32)
                                iot = reg.varange(dt.uint32(0), dt.uint32)
                                hi_idx = reg.vadds(
                                    reg.vbitwise_and(iot, reg.vdups(dt.uint32(31), dtype=dt.uint32), mask=m32),
                                    dt.uint32(32),
                                    mask=m32,
                                )
                                z0_u = reg.vdups(dt.uint32(0), dtype=dt.uint32)
                                c_8 = reg.vdups(dt.uint32(8), dtype=dt.uint32)
                                c_254 = reg.vdups(dt.uint32(254), dtype=dt.uint32)
                                c_tiny = reg.vdups(dt.uint32(0x00800000), dtype=dt.uint32)
                                for chk_q in dsl_range(8):
                                    r0 = reg.vload(y_f32_row, chk_q * 128)
                                    r1 = reg.vload(y_f32_row, chk_q * 128 + 64)
                                    a0 = reg.vreinterpret(reg.vabs(r0, mask=m32), dt.uint32)
                                    a1 = reg.vreinterpret(reg.vabs(r1, mask=m32), dt.uint32)
                                    m0_lo = reg.vgather_reg(reg.vreduce_max(a0, mask=vl32), z0_u)
                                    m0_hi = reg.vgather_reg(
                                        reg.vreduce_max(reg.vgather_reg(a0, hi_idx), mask=vl32), z0_u
                                    )
                                    m1_lo = reg.vgather_reg(reg.vreduce_max(a1, mask=vl32), z0_u)
                                    m1_hi = reg.vgather_reg(
                                        reg.vreduce_max(reg.vgather_reg(a1, hi_idx), mask=vl32), z0_u
                                    )
                                    p0 = reg.vmax(reg.vselect(m0_lo, m0_hi, cond_mask=vl32), c_tiny, mask=m32)
                                    p1 = reg.vmax(reg.vselect(m1_lo, m1_hi, cond_mask=vl32), c_tiny, mask=m32)
                                    er0 = reg.vshr(p0, 23, mask=m32)
                                    er1 = reg.vshr(p1, 23, mask=m32)
                                    c0 = reg.vmin(
                                        reg.vselect(
                                            reg.vsub(er0, c_8, mask=m32), z0_u, cond_mask=reg.vge(er0, c_8, mask=m32)
                                        ),
                                        c_254,
                                        mask=m32,
                                    )
                                    c1 = reg.vmin(
                                        reg.vselect(
                                            reg.vsub(er1, c_8, mask=m32), z0_u, cond_mask=reg.vge(er1, c_8, mask=m32)
                                        ),
                                        c_254,
                                        mask=m32,
                                    )
                                    inv0 = reg.vreinterpret(
                                        reg.vshl(reg.vsub(c_254, c0, mask=m32), 23, mask=m32), dt.float32
                                    )
                                    inv1 = reg.vreinterpret(
                                        reg.vshl(reg.vsub(c_254, c1, mask=m32), 23, mask=m32), dt.float32
                                    )
                                    z0 = reg.vmaxs(
                                        reg.vmins(reg.vmul(r0, inv0, mask=m32), dt.float32(448.0), mask=m32),
                                        dt.float32(-448.0),
                                        mask=m32,
                                    )
                                    z1 = reg.vmaxs(
                                        reg.vmins(reg.vmul(r1, inv1, mask=m32), dt.float32(448.0), mask=m32),
                                        dt.float32(-448.0),
                                        mask=m32,
                                    )
                                    reg.vstore_pack(
                                        q_row,
                                        chk_q * 128 + 0,
                                        reg.vcast(z0, dt.float8_e4m3fn, mask=m32, saturate=True),
                                        m32,
                                        pack_mode=reg.PackMode.B32_TO_B8,
                                    )
                                    reg.vstore_pack(
                                        q_row,
                                        chk_q * 128 + 64,
                                        reg.vcast(z1, dt.float8_e4m3fn, mask=m32, saturate=True),
                                        m32,
                                        pack_mode=reg.PackMode.B32_TO_B8,
                                    )
                                    reg.vstore_first(sf_row, chk_q * 4 + 0, reg.vreinterpret_lanes(c0, dt.uint8))
                                    reg.vstore_first(
                                        sf_row,
                                        chk_q * 4 + 1,
                                        reg.vreinterpret_lanes(reg.vgather_reg(c0, hi_idx), dt.uint8),
                                    )
                                    reg.vstore_first(sf_row, chk_q * 4 + 2, reg.vreinterpret_lanes(c1, dt.uint8))
                                    reg.vstore_first(
                                        sf_row,
                                        chk_q * 4 + 3,
                                        reg.vreinterpret_lanes(reg.vgather_reg(c1, hi_idx), dt.uint8),
                                    )
                                reg.vmem_bar(mode="vst_vld")
                            vec_pipe_barrier(PIPE.ALL)
                        else:
                            _quant_dual_group(y_f32_row, q_row, sf_row, 16)
                        mem_copy(y_fp8_gm[tok2 : tok2 + 1, c2_off : c2_off + P2_W].reshape(P2_W), q_row)
                        mem_copy(
                            from_tensor(y_sf_gm, dt.uint8, make_layout((32,)), offset=tok2 * (H_DIM // 32) + chk2 * 32),
                            sf_row,
                        )
                    BlockSync("all_vec_to_cube", flag_id=sync_contract.W4A_N1_SHARED_INPUT_READY).arrive(PIPE.MTE3)
                    set_ctrl(saved & ~((1 << 60) | (1 << 56) | (1 << 48)))
                    if aiv_id < p2_aivs:
                        tok_d = aiv_id // 5
                        c1024_d = aiv_id - tok_d * 5
                        x_ub_d = from_tensor(fn_raw, dt.bfloat16, make_layout((1024,)), offset=7168)
                        bf_tmp_d = from_tensor(fn_raw, dt.bfloat16, make_layout((128,)), offset=16384)
                        q_tmp_d = from_tensor(nr_f32, dt.fp4x2_e2m1, make_layout((512,)), offset=0)
                        q_u32_d = from_tensor(nr_f32, dt.uint32, make_layout((64,)), offset=0)
                        q_out_d = from_tensor(fn_raw, dt.uint8, make_layout((4 * 512,)), offset=17408)
                        sf_out_d = from_tensor(fn_raw, dt.uint8, make_layout((4 * 32,)), offset=19456)
                        with vf(mode="simd"):
                            m32 = reg.full_mask()
                            m16 = reg.full_mask(elem_bits=16)
                            m8 = reg.full_mask(elem_bits=8)
                            vl32 = reg.create_mask("vl32", elem_bits=32)
                            iot = reg.varange(dt.uint32(0), dt.uint32)
                            hi_idx = reg.vadds(
                                reg.vbitwise_and(iot, reg.vdups(dt.uint32(31), dtype=dt.uint32), mask=m32),
                                dt.uint32(32),
                                mask=m32,
                            )
                            z0_u = reg.vdups(dt.uint32(0), dtype=dt.uint32)
                            c_bit = reg.vdups(dt.uint32(0x003FFFFF), dtype=dt.uint32)
                            c_2 = reg.vdups(dt.uint32(2), dtype=dt.uint32)
                            c_3 = reg.vdups(dt.uint32(3), dtype=dt.uint32)
                            c_254 = reg.vdups(dt.uint32(254), dtype=dt.uint32)
                            c_253 = reg.vdups(dt.uint32(253), dtype=dt.uint32)
                            tiny = reg.vdups(dt.float32(1.0e-30), dtype=dt.float32)
                            for chk in range_constexpr(0, 8):
                                r0 = reg.vcast(
                                    reg.vload_unpack(x_ub_d, chk * 128, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                    dt.float32,
                                    mask=m32,
                                )
                                r1 = reg.vcast(
                                    reg.vload_unpack(x_ub_d, chk * 128 + 64, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                    dt.float32,
                                    mask=m32,
                                )
                                a0, a1 = reg.vabs(r0, mask=m32), reg.vabs(r1, mask=m32)
                                m0_lo = reg.vgather_reg(reg.vreduce_max(a0, mask=vl32), z0_u)
                                m0_hi = reg.vgather_reg(reg.vreduce_max(reg.vgather_reg(a0, hi_idx), mask=vl32), z0_u)
                                m1_lo = reg.vgather_reg(reg.vreduce_max(a1, mask=vl32), z0_u)
                                m1_hi = reg.vgather_reg(reg.vreduce_max(reg.vgather_reg(a1, hi_idx), mask=vl32), z0_u)
                                mx0, mx1 = (
                                    reg.vselect(m0_lo, m0_hi, cond_mask=vl32),
                                    reg.vselect(m1_lo, m1_hi, cond_mask=vl32),
                                )
                                u0, u1 = (
                                    reg.vreinterpret(reg.vmax(mx0, tiny, mask=m32), dt.uint32),
                                    reg.vreinterpret(reg.vmax(mx1, tiny, mask=m32), dt.uint32),
                                )
                                e0 = reg.vmin(
                                    reg.vsub(reg.vshr(reg.vadd(u0, c_bit, mask=m32), 23, mask=m32), c_2, mask=m32),
                                    c_253,
                                    mask=m32,
                                )
                                e1 = reg.vmin(
                                    reg.vsub(reg.vshr(reg.vadd(u1, c_bit, mask=m32), 23, mask=m32), c_2, mask=m32),
                                    c_253,
                                    mask=m32,
                                )
                                inv0 = reg.vreinterpret(
                                    reg.vshl(reg.vsub(c_254, e0, mask=m32), 23, mask=m32), dt.float32
                                )
                                inv1 = reg.vreinterpret(
                                    reg.vshl(reg.vsub(c_254, e1, mask=m32), 23, mask=m32), dt.float32
                                )
                                n0, n1 = reg.vmul(r0, inv0, mask=m32), reg.vmul(r1, inv1, mask=m32)
                                for s_i in range_constexpr(4):
                                    reg.vstore_pack(
                                        bf_tmp_d,
                                        0,
                                        reg.vcast(n0, dt.bfloat16, mask=m32, rounding=RoundingMode.RN),
                                        m32,
                                        pack_mode=reg.PackMode.B32_TO_B16,
                                    )
                                    reg.vstore_pack(
                                        bf_tmp_d,
                                        64,
                                        reg.vcast(n1, dt.bfloat16, mask=m32, rounding=RoundingMode.RN),
                                        m32,
                                        pack_mode=reg.PackMode.B32_TO_B16,
                                    )
                                    reg.vmem_bar(mode="vst_vld")
                                    q_fp4 = reg.vcast(
                                        reg.vload(bf_tmp_d, 0),
                                        dt.fp4x2_e2m1,
                                        mask=m16,
                                        rounding=RoundingMode.RN,
                                        reg_layout=RegLayout.ZERO,
                                    )
                                    reg.vstore(q_tmp_d, 0, q_fp4, m8)
                                    reg.vmem_bar(mode="vst_vld")
                                    reg.vstore_pack(
                                        q_out_d,
                                        s_i * 512 + chk * 64,
                                        reg.vload(q_u32_d, 0),
                                        m32,
                                        pack_mode=reg.PackMode.B32_TO_B8,
                                    )
                                    reg.vstore_first(
                                        sf_out_d, s_i * 32 + chk * 4 + 0, reg.vreinterpret_lanes(e0, dt.uint8)
                                    )
                                    reg.vstore_first(
                                        sf_out_d,
                                        s_i * 32 + chk * 4 + 1,
                                        reg.vreinterpret_lanes(reg.vgather_reg(e0, hi_idx), dt.uint8),
                                    )
                                    reg.vstore_first(
                                        sf_out_d, s_i * 32 + chk * 4 + 2, reg.vreinterpret_lanes(e1, dt.uint8)
                                    )
                                    reg.vstore_first(
                                        sf_out_d,
                                        s_i * 32 + chk * 4 + 3,
                                        reg.vreinterpret_lanes(reg.vgather_reg(e1, hi_idx), dt.uint8),
                                    )
                                    if dsl.const_expr(s_i < 3):
                                        reg.vstore(
                                            bf_tmp_d,
                                            0,
                                            reg.vcast(q_fp4, dt.bfloat16, mask=m8, reg_layout=RegLayout.ZERO),
                                            m16,
                                        )
                                        reg.vmem_bar(mode="vst_vld")
                                        dq0 = reg.vcast(
                                            reg.vload_unpack(bf_tmp_d, 0, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                            dt.float32,
                                            mask=m32,
                                        )
                                        dq1 = reg.vcast(
                                            reg.vload_unpack(bf_tmp_d, 64, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                            dt.float32,
                                            mask=m32,
                                        )
                                        if dsl.const_expr(s_i >= 1):
                                            n0, n1 = (
                                                reg.vmuls(reg.vsub(n0, dq0, mask=m32), dt.float32(8.0), mask=m32),
                                                reg.vmuls(reg.vsub(n1, dq1, mask=m32), dt.float32(8.0), mask=m32),
                                            )
                                            e0, e1 = reg.vsub(e0, c_3, mask=m32), reg.vsub(e1, c_3, mask=m32)
                                        else:
                                            n0, n1 = (
                                                reg.vmuls(reg.vsub(n0, dq0, mask=m32), dt.float32(4.0), mask=m32),
                                                reg.vmuls(reg.vsub(n1, dq1, mask=m32), dt.float32(4.0), mask=m32),
                                            )
                                            e0, e1 = reg.vsub(e0, c_2, mask=m32), reg.vsub(e1, c_2, mask=m32)
                            reg.vmem_bar(mode="vst_vld")

                        vec_pipe_barrier(PIPE.ALL)
                        for s_i in range_constexpr(4):
                            mem_copy(
                                from_tensor(
                                    n1_xfp4,
                                    dt.uint8,
                                    make_layout((512,)),
                                    offset=(tok_d * 4 + s_i) * (H_DIM // 2) + c1024_d * 512,
                                ),
                                from_tensor(fn_raw, dt.uint8, make_layout((512,)), offset=17408 + s_i * 512),
                            )
                            mem_copy(
                                from_tensor(
                                    n1_sxfp4,
                                    dt.uint8,
                                    make_layout((32,)),
                                    offset=(tok_d * 4 + s_i) * (H_DIM // 32) + c1024_d * 32,
                                ),
                                from_tensor(fn_raw, dt.uint8, make_layout((32,)), offset=19456 + s_i * 32),
                            )
                        vec_pipe_barrier(PIPE.MTE3)
                        if dsl.const_expr(n1_full):
                            BlockSync("all_vec_to_cube", flag_id=sync_contract.W4A_X_FP4).arrive(PIPE.MTE3)
                    elif dsl.const_expr(n1_full):
                        BlockSync("all_vec_to_cube", flag_id=sync_contract.W4A_X_FP4).arrive(PIPE.MTE3)
                    BlockSync("all_cube_to_vec", flag_id=sync_contract.W4A_N1_GATE_LOGITS).wait(PIPE.S)
                    if dsl.const_expr(is_draft_n1):
                        if aiv_id >= 30 and aiv_id < 35:
                            row_g = aiv_id - 30
                            xx_n1 = from_tensor(fn_raw, dt.float32, make_layout((1024,)), offset=0)
                            cb_n1 = from_tensor(fn_raw, dt.float32, make_layout((128,)), offset=12288)
                            sc_n1 = from_tensor(fn_raw, dt.float32, make_layout((128,)), offset=13824)
                            rk_n1 = from_tensor(fn_raw, dt.float32, make_layout((128,)), offset=15360)
                            tp_n1 = from_tensor(fn_raw, dt.int32, make_layout((128,)), offset=16896)
                            wt_n1 = from_tensor(fn_raw, dt.float32, make_layout((64,)), offset=17408)
                            mem_copy(xx_n1, n1_logits[row_g : row_g + 1, 0:1024].reshape(1024))
                            vec_pipe_barrier(PIPE.ALL)
                            with vf(mode="simd"):
                                m = reg.full_mask()
                                take, _ = reg.update_mask(3, elem_bits=32)
                                one = reg.vdups(dt.float32(1), dtype=dt.float32)
                                for j in dsl_range(2, unroll=2):
                                    o_k = j * 64
                                    z0 = reg.vadd(reg.vload(xx_n1, o_k), reg.vload(xx_n1, 128 + o_k), mask=m)
                                    z1 = reg.vadd(reg.vload(xx_n1, 256 + o_k), reg.vload(xx_n1, 384 + o_k), mask=m)
                                    z2 = reg.vadd(reg.vload(xx_n1, 512 + o_k), reg.vload(xx_n1, 640 + o_k), mask=m)
                                    z3 = reg.vadd(reg.vload(xx_n1, 768 + o_k), reg.vload(xx_n1, 896 + o_k), mask=m)
                                    z = reg.vadd(reg.vadd(z0, z1, mask=m), reg.vadd(z2, z3, mask=m), mask=m)
                                    a_v = reg.vexp(reg.vmuls(reg.vabs(z, mask=m), dt.float32(-0.5), mask=m), mask=m)
                                    t_v = reg.vsub(one, reg.vmul(a_v, a_v, mask=m), mask=m)
                                    p_v = reg.vdups(dt.float32(0.000471802573883906), dtype=dt.float32)
                                    p_v = reg.vmadd(
                                        p_v,
                                        t_v,
                                        reg.vdups(dt.float32(-0.0004226923920214176), dtype=dt.float32),
                                        mask=m,
                                    )
                                    p_v = reg.vmadd(
                                        p_v,
                                        t_v,
                                        reg.vdups(dt.float32(-8.536428504157811e-05), dtype=dt.float32),
                                        mask=m,
                                    )
                                    p_v = reg.vmadd(
                                        p_v, t_v, reg.vdups(dt.float32(0.002192076062783599), dtype=dt.float32), mask=m
                                    )
                                    p_v = reg.vmadd(
                                        p_v, t_v, reg.vdups(dt.float32(0.000292900949716568), dtype=dt.float32), mask=m
                                    )
                                    p_v = reg.vmadd(
                                        p_v, t_v, reg.vdups(dt.float32(0.004986039828509092), dtype=dt.float32), mask=m
                                    )
                                    p_v = reg.vmadd(
                                        p_v, t_v, reg.vdups(dt.float32(0.011144610121846199), dtype=dt.float32), mask=m
                                    )
                                    p_v = reg.vmadd(
                                        p_v, t_v, reg.vdups(dt.float32(0.03287079185247421), dtype=dt.float32), mask=m
                                    )
                                    p_v = reg.vmadd(
                                        p_v, t_v, reg.vdups(dt.float32(0.11599518358707428), dtype=dt.float32), mask=m
                                    )
                                    p_v = reg.vmadd(
                                        p_v, t_v, reg.vdups(dt.float32(0.8325546383857727), dtype=dt.float32), mask=m
                                    )
                                    neg = reg.vmul(a_v, p_v, mask=m)
                                    pos = reg.vsqrt(
                                        reg.vmula(reg.vmaxs(z, dt.float32(0), mask=m), neg, neg, mask=m), mask=m
                                    )
                                    s_v = reg.vselect(pos, neg, cond_mask=reg.vgts(z, dt.float32(0), mask=m))
                                    reg.vstore(sc_n1, o_k, s_v, m)
                                    reg.vstore(rk_n1, o_k, reg.vadd(s_v, reg.vload(cb_n1, o_k), mask=m), m)
                                reg.vmem_bar(mode="vst_vld")
                                lanes = reg.varange(dt.int32(0), dt.int32)
                                zero_i = reg.vdups(dt.int32(0), dtype=dt.int32)
                                invalid = reg.vdups(dt.int32(127), dtype=dt.int32)
                                exclude = reg.vdups(dt.float32(-3e38), dtype=dt.float32)
                                ranks0, ranks1 = reg.vload(rk_n1, 0), reg.vload(rk_n1, 64)
                                ids0, ids1 = lanes, reg.vadds(lanes, dt.int32(64), mask=m)
                                chosen = zero_i
                                for k_t in dsl_range(3, unroll=3):
                                    c01 = reg.vge(ranks0, ranks1, mask=m)
                                    best_val = reg.vselect(ranks0, ranks1, cond_mask=c01)
                                    best_id = reg.vselect(ids0, ids1, cond_mask=c01)
                                    peak = reg.vdup(reg.vreduce_max(best_val, mask=m), mask=m)
                                    cand = reg.vselect(best_id, invalid, cond_mask=reg.veq(best_val, peak, mask=m))
                                    idx = reg.vdup(reg.vreduce_min(cand, mask=m), mask=m)
                                    chosen = reg.vselect(idx, chosen, cond_mask=reg.veqs(lanes, dt.int32(k_t), mask=m))
                                    ranks0 = reg.vselect(exclude, ranks0, cond_mask=reg.veq(ids0, idx, mask=m))
                                    ranks1 = reg.vselect(exclude, ranks1, cond_mask=reg.veq(ids1, idx, mask=m))
                                val = reg.vgather(sc_n1, reg.vreinterpret(chosen, dt.uint32), mask=take)
                                denom = reg.vadds(
                                    reg.vdup(reg.vreduce_sum(val, mask=take), mask=m), dt.float32(1e-20), mask=m
                                )
                                gain = reg.vmuls(reg.vdiv(val, denom, mask=take), dt.float32(1.0), mask=take)
                                reg.vstore(wt_n1, 0, gain, take)
                                reg.vstore_interleave(tp_n1, 0, chosen, zero_i)
                                reg.vmem_bar(mode="vst_vld")
                            vec_pipe_barrier(PIPE.ALL)
                            mem_copy(n1_prob[row_g * 3 : row_g * 3 + 3], wt_n1[:3])
                            mem_copy(
                                n1_ids[row_g * 3 : row_g * 3 + 3],
                                from_tensor(tp_n1, dt.int64, make_layout((3,)), data_format="nd"),
                            )
                    elif aiv_id >= 30 and aiv_id < 36:
                        row_g = aiv_id - 30
                        cb_n1 = from_tensor(fn_raw, dt.float32, make_layout((384,)), offset=12288)
                        sc_n1 = from_tensor(fn_raw, dt.float32, make_layout((384,)), offset=13824)
                        rk_n1 = from_tensor(fn_raw, dt.float32, make_layout((384,)), offset=15360)
                        tp_n1 = from_tensor(fn_raw, dt.int32, make_layout((128,)), offset=16896)
                        wt_n1 = from_tensor(fn_raw, dt.float32, make_layout((64,)), offset=17408)
                        if dsl.const_expr(use_fast_gate):
                            xx_n1 = from_tensor(fn_raw, dt.float32, make_layout((1536,)), offset=0)
                            mem_copy(xx_n1, n1_logits[row_g : row_g + 1, 0:1536].reshape(1536))
                        else:
                            xx_n1 = from_tensor(fn_raw, dt.float32, make_layout((3072,)), offset=0)
                            mem_copy(xx_n1, n1_logits[row_g : row_g + 1, None].reshape(3072))
                        vec_pipe_barrier(PIPE.ALL)
                        with vf(mode="simd"):
                            m = reg.full_mask()
                            take, _ = reg.update_mask(6, elem_bits=32)
                            one = reg.vdups(dt.float32(1), dtype=dt.float32)
                            for j in dsl_range(6, unroll=6):
                                if dsl.const_expr(use_fast_gate):
                                    z0 = reg.vadd(reg.vload(xx_n1, j * 64), reg.vload(xx_n1, 384 + j * 64), mask=m)
                                    z1 = reg.vadd(
                                        reg.vload(xx_n1, 768 + j * 64), reg.vload(xx_n1, 1152 + j * 64), mask=m
                                    )
                                    z = reg.vadd(z0, z1, mask=m)
                                else:
                                    z = reg.vload(xx_n1, j * 64)
                                    z = reg.vadd(z, reg.vload(xx_n1, 384 + j * 64), mask=m)
                                    z = reg.vadd(z, reg.vload(xx_n1, 768 + j * 64), mask=m)
                                    z = reg.vadd(z, reg.vload(xx_n1, 1152 + j * 64), mask=m)
                                    z = reg.vadd(z, reg.vload(xx_n1, 1536 + j * 64), mask=m)
                                    z = reg.vadd(z, reg.vload(xx_n1, 1920 + j * 64), mask=m)
                                    z = reg.vadd(z, reg.vload(xx_n1, 2304 + j * 64), mask=m)
                                    z = reg.vadd(z, reg.vload(xx_n1, 2688 + j * 64), mask=m)
                                a_v = reg.vexp(reg.vmuls(reg.vabs(z, mask=m), dt.float32(-0.5), mask=m), mask=m)
                                t_v = reg.vsub(one, reg.vmul(a_v, a_v, mask=m), mask=m)
                                p_v = reg.vdups(dt.float32(0.000471802573883906), dtype=dt.float32)
                                p_v = reg.vmadd(
                                    p_v, t_v, reg.vdups(dt.float32(-0.0004226923920214176), dtype=dt.float32), mask=m
                                )
                                p_v = reg.vmadd(
                                    p_v, t_v, reg.vdups(dt.float32(-8.536428504157811e-05), dtype=dt.float32), mask=m
                                )
                                p_v = reg.vmadd(
                                    p_v, t_v, reg.vdups(dt.float32(0.002192076062783599), dtype=dt.float32), mask=m
                                )
                                p_v = reg.vmadd(
                                    p_v, t_v, reg.vdups(dt.float32(0.000292900949716568), dtype=dt.float32), mask=m
                                )
                                p_v = reg.vmadd(
                                    p_v, t_v, reg.vdups(dt.float32(0.004986039828509092), dtype=dt.float32), mask=m
                                )
                                p_v = reg.vmadd(
                                    p_v, t_v, reg.vdups(dt.float32(0.011144610121846199), dtype=dt.float32), mask=m
                                )
                                p_v = reg.vmadd(
                                    p_v, t_v, reg.vdups(dt.float32(0.03287079185247421), dtype=dt.float32), mask=m
                                )
                                p_v = reg.vmadd(
                                    p_v, t_v, reg.vdups(dt.float32(0.11599518358707428), dtype=dt.float32), mask=m
                                )
                                p_v = reg.vmadd(
                                    p_v, t_v, reg.vdups(dt.float32(0.8325546383857727), dtype=dt.float32), mask=m
                                )
                                neg = reg.vmul(a_v, p_v, mask=m)
                                pos = reg.vsqrt(
                                    reg.vmula(reg.vmaxs(z, dt.float32(0), mask=m), neg, neg, mask=m), mask=m
                                )
                                s_v = reg.vselect(pos, neg, cond_mask=reg.vgts(z, dt.float32(0), mask=m))
                                reg.vstore(sc_n1, j * 64, s_v, m)
                                reg.vstore(rk_n1, j * 64, reg.vadd(s_v, reg.vload(cb_n1, j * 64), mask=m), m)
                            reg.vmem_bar(mode="vst_vld")
                            lanes = reg.varange(dt.int32(0), dt.int32)
                            zero_i = reg.vdups(dt.int32(0), dtype=dt.int32)
                            invalid = reg.vdups(dt.int32(383), dtype=dt.int32)
                            exclude = reg.vdups(dt.float32(-3e38), dtype=dt.float32)
                            ranks0, ranks1, ranks2 = reg.vload(rk_n1, 0), reg.vload(rk_n1, 64), reg.vload(rk_n1, 128)
                            ranks3, ranks4, ranks5 = reg.vload(rk_n1, 192), reg.vload(rk_n1, 256), reg.vload(rk_n1, 320)
                            ids0 = lanes
                            ids1, ids2 = reg.vadds(lanes, dt.int32(64), mask=m), reg.vadds(lanes, dt.int32(128), mask=m)
                            ids3, ids4 = (
                                reg.vadds(lanes, dt.int32(192), mask=m),
                                reg.vadds(lanes, dt.int32(256), mask=m),
                            )
                            ids5 = reg.vadds(lanes, dt.int32(320), mask=m)
                            chosen = zero_i
                            for k_t in dsl_range(6, unroll=6):
                                c01 = reg.vge(ranks0, ranks1, mask=m)
                                m01, i01 = (
                                    reg.vselect(ranks0, ranks1, cond_mask=c01),
                                    reg.vselect(ids0, ids1, cond_mask=c01),
                                )
                                c23 = reg.vge(ranks2, ranks3, mask=m)
                                m23, i23 = (
                                    reg.vselect(ranks2, ranks3, cond_mask=c23),
                                    reg.vselect(ids2, ids3, cond_mask=c23),
                                )
                                c45 = reg.vge(ranks4, ranks5, mask=m)
                                m45, i45 = (
                                    reg.vselect(ranks4, ranks5, cond_mask=c45),
                                    reg.vselect(ids4, ids5, cond_mask=c45),
                                )
                                c0123 = reg.vge(m01, m23, mask=m)
                                m0123, i0123 = (
                                    reg.vselect(m01, m23, cond_mask=c0123),
                                    reg.vselect(i01, i23, cond_mask=c0123),
                                )
                                call = reg.vge(m0123, m45, mask=m)
                                best_val, best_id = (
                                    reg.vselect(m0123, m45, cond_mask=call),
                                    reg.vselect(i0123, i45, cond_mask=call),
                                )
                                peak = reg.vdup(reg.vreduce_max(best_val, mask=m), mask=m)
                                cand = reg.vselect(best_id, invalid, cond_mask=reg.veq(best_val, peak, mask=m))
                                idx = reg.vdup(reg.vreduce_min(cand, mask=m), mask=m)
                                chosen = reg.vselect(idx, chosen, cond_mask=reg.veqs(lanes, dt.int32(k_t), mask=m))
                                ranks0 = reg.vselect(exclude, ranks0, cond_mask=reg.veq(ids0, idx, mask=m))
                                ranks1 = reg.vselect(exclude, ranks1, cond_mask=reg.veq(ids1, idx, mask=m))
                                ranks2 = reg.vselect(exclude, ranks2, cond_mask=reg.veq(ids2, idx, mask=m))
                                ranks3 = reg.vselect(exclude, ranks3, cond_mask=reg.veq(ids3, idx, mask=m))
                                ranks4 = reg.vselect(exclude, ranks4, cond_mask=reg.veq(ids4, idx, mask=m))
                                ranks5 = reg.vselect(exclude, ranks5, cond_mask=reg.veq(ids5, idx, mask=m))
                            val = reg.vgather(sc_n1, reg.vreinterpret(chosen, dt.uint32), mask=take)
                            denom = reg.vadds(
                                reg.vdup(reg.vreduce_sum(val, mask=take), mask=m), dt.float32(1e-20), mask=m
                            )
                            gain = reg.vmuls(reg.vdiv(val, denom, mask=take), dt.float32(1.0), mask=take)
                            reg.vstore(wt_n1, 0, gain, take)
                            reg.vstore_interleave(tp_n1, 0, chosen, zero_i)
                            reg.vmem_bar(mode="vst_vld")
                        mem_copy(n1_prob[row_g * 6 : row_g * 6 + 6], wt_n1[:6])
                        mem_copy(
                            n1_ids[row_g * 6 : row_g * 6 + 6],
                            from_tensor(tp_n1, dt.int64, make_layout((6,)), data_format="nd"),
                        )
                    s_n1_meta = BlockSync("all_vec_to_vec", flag_id=sync_contract.W4A_N1_META)
                    s_n1_meta.arrive(PIPE.MTE3)
                    s_n1_meta.wait(PIPE.S)
                    if aiv_id == 30:
                        raw_m = from_tensor(fn_raw, dt.int64, make_layout((64,)), offset=0)
                        pr_m = from_tensor(fn_raw, dt.float32, make_layout((64,)), offset=512)
                        ky_m = from_tensor(fn_raw, dt.int32, make_layout((64,)), offset=768)
                        or_m = from_tensor(fn_raw, dt.int32, make_layout((64,)), offset=1024)
                        mt_m = from_tensor(fn_raw, dt.int32, make_layout((128,)), offset=1280)
                        mem_copy(
                            raw_m[: 15 if is_draft_n1 else 36],
                            n1_ids[: 15 if is_draft_n1 else 36],
                            options=copy_options(pad_val=0),
                        )
                        mem_copy(
                            pr_m[: 15 if is_draft_n1 else 36],
                            n1_prob[: 15 if is_draft_n1 else 36],
                            options=copy_options(pad_val=0),
                        )
                        words_m = from_tensor(fn_raw, dt.int32, make_layout((128,)), offset=0)
                        vec_pipe_barrier(PIPE.ALL)
                        with vf(mode="simd"):
                            m = reg.full_mask()
                            lanes = reg.varange(dt.int32(0), dt.int32)
                            zero_i = reg.vdups(dt.int32(0), dtype=dt.int32)
                            one_i = reg.vdups(dt.int32(1), dtype=dt.int32)
                            tail_i = reg.vdups(dt.int32(63), dtype=dt.int32)
                            c_ffff = reg.vdups(dt.int32(0xFFFF), dtype=dt.int32)
                            valid = reg.vlts(lanes, dt.int32(15 if is_draft_n1 else 36), mask=m)
                            exp, _ = reg.vload_deinterleave(words_m, 0)
                            pf = reg.vmaxs(reg.vload(pr_m, 0), dt.float32(0.0), mask=m)
                            pu = reg.vreinterpret(pf, dt.uint32)
                            p16 = reg.vmin(reg.vreinterpret(reg.vshr(pu, 15, mask=m), dt.int32), c_ffff, mask=m)
                            inv_p16 = reg.vsub(c_ffff, p16, mask=m)
                            key = reg.vbitwise_or(
                                reg.vbitwise_or(reg.vshl(exp, 22, mask=m), reg.vshl(inv_p16, 6, mask=m), mask=m),
                                lanes,
                                mask=m,
                            )
                            reg.vstore(ky_m, 0, key, m)
                            reg.vstore(mt_m, 0, zero_i, m)
                            reg.vstore(mt_m, 64, zero_i, m)
                            reg.vmem_bar(mode="vst_vld")
                            rk = zero_i
                            for i_r in dsl_range(15 if is_draft_n1 else 36, unroll=5 if is_draft_n1 else 6):
                                peer = reg.vload_broadcast(ky_m, i_r)
                                rk = reg.vadd(
                                    rk, reg.vselect(one_i, zero_i, cond_mask=reg.vgt(key, peer, mask=m)), mask=m
                                )
                            reg.vscatter(or_m, key, reg.vreinterpret(rk, dt.uint32), mask=valid)
                            reg.vmem_bar(mode="vst_vld")
                            skey = reg.vselect(
                                reg.vload(or_m, 0), reg.vdups(dt.int32(0x7FFFFFFF), dtype=dt.int32), cond_mask=valid
                            )
                            e_v = reg.vshr(skey, 22, mask=m)
                            orig = reg.vbitwise_and(skey, tail_i, mask=m)
                            prev = reg.vbitwise_and(reg.vadds(lanes, dt.int32(63), mask=m), tail_i, mask=m)
                            first = reg.vne(e_v, reg.vgather_reg(e_v, reg.vreinterpret(prev, dt.uint32)), mask=valid)
                            prefix = reg.vselect(one_i, zero_i, cond_mask=first)
                            for j_p in dsl_range(6, unroll=6):
                                step_p = 1 << j_p
                                pred = reg.vges(lanes, dt.int32(step_p), mask=m)
                                back = reg.vbitwise_and(reg.vadds(lanes, dt.int32(64 - step_p), mask=m), tail_i, mask=m)
                                prefix = reg.vadd(
                                    prefix,
                                    reg.vselect(
                                        reg.vgather_reg(prefix, reg.vreinterpret(back, dt.uint32)),
                                        zero_i,
                                        cond_mask=pred,
                                    ),
                                    mask=m,
                                )
                            u_v = reg.vsub(prefix, one_i, mask=m)
                            reg.vstore_first(mt_m, 0, reg.vreduce_max(prefix, mask=valid))
                            tok_v = reg.vshr(
                                reg.vmul(orig, reg.vdups(dt.int32(86 if is_draft_n1 else 43), dtype=dt.int32), mask=m),
                                8,
                                mask=m,
                            )
                            bit = reg.vselect(one_i, zero_i, cond_mask=reg.veq(tok_v, zero_i, mask=m))
                            for tk_b in range_constexpr(1, t_dim):
                                bit = reg.vselect(
                                    reg.vdups(dt.int32(1 << tk_b), dtype=dt.int32),
                                    bit,
                                    cond_mask=reg.veq(tok_v, reg.vdups(dt.int32(tk_b), dtype=dt.int32), mask=m),
                                )
                            tmask = reg.vselect(bit, zero_i, cond_mask=valid)
                            cnt = reg.vselect(one_i, zero_i, cond_mask=valid)
                            for j_c in dsl_range(3, unroll=3):
                                step_c = 1 << j_c
                                nxt = reg.vbitwise_and(reg.vadds(lanes, dt.int32(step_c), mask=m), tail_i, mask=m)
                                same = reg.veq(e_v, reg.vgather_reg(e_v, reg.vreinterpret(nxt, dt.uint32)), mask=valid)
                                tmask = reg.vbitwise_or(
                                    tmask,
                                    reg.vselect(
                                        reg.vgather_reg(tmask, reg.vreinterpret(nxt, dt.uint32)), zero_i, cond_mask=same
                                    ),
                                    mask=m,
                                )
                                cnt = reg.vadd(
                                    cnt,
                                    reg.vselect(
                                        reg.vgather_reg(cnt, reg.vreinterpret(nxt, dt.uint32)), zero_i, cond_mask=same
                                    ),
                                    mask=m,
                                )
                            desc = reg.vbitwise_or(
                                reg.vbitwise_or(e_v, reg.vshl(tmask, 10, mask=m), mask=m),
                                reg.vbitwise_or(reg.vshl(lanes, 16, mask=m), reg.vshl(cnt, 22, mask=m), mask=m),
                                mask=m,
                            )
                            reg.vscatter(
                                mt_m, desc, reg.vreinterpret(reg.vadd(u_v, one_i, mask=m), dt.uint32), mask=first
                            )
                            reg.vscatter(
                                mt_m,
                                orig,
                                reg.vreinterpret(reg.vadds(lanes, dt.int32(40), mask=m), dt.uint32),
                                mask=valid,
                            )
                            reg.vscatter(
                                mt_m,
                                reg.vbitwise_or(reg.vshl(u_v, 3, mask=m), tok_v, mask=m),
                                reg.vreinterpret(reg.vadds(lanes, dt.int32(80), mask=m), dt.uint32),
                                mask=valid,
                            )
                            reg.vmem_bar(mode="vst_vld")
                        vec_pipe_barrier(PIPE.ALL)
                        mem_copy(n1_meta[:128], mt_m[:128])
                        vec_pipe_barrier(PIPE.MTE3)
                    if dsl.const_expr(n1_full):
                        BlockSync("all_vec_to_cube", flag_id=sync_contract.W4A_META).arrive(PIPE.MTE3)
                        BlockSync("all_cube_to_vec", flag_id=sync_contract.W4A_SH13).wait(PIPE.S)

            set_ctrl(saved)

    return w4a_push32_mhc


def w4a_tensor_specs(spec: FusedLayerSpec) -> tuple:
    """Return the immutable W4A argument layout, including optional N1 head."""
    from ..moe.fp4_moe import DEDUP_META_I32, DSPARK_EXPERTS, DSPARK_ROUTES, LIVE_K, N_UP, TARGET_EXPERTS, TARGET_ROUTES

    t_dim = spec.num_tokens
    sp = dsl.TensorSpec
    base_specs = [
        sp((t_dim, HEADS, HEAD_DIM), dt.bfloat16),
        sp((t_dim, ROPE_DIM), dt.float32),
        sp((t_dim, ROPE_DIM), dt.float32),
        sp((1, F_DIM, O_LORA), dt.float8_e4m3fn, storage_format="nz"),
        sp((1, 64, O_LORA, 2), dt.uint8),
        sp((O_LORA, H_DIM), dt.float8_e4m3fn, storage_format="nz"),
        sp((16, H_DIM, 2), dt.uint8),
        sp((TILE_M, F_DIM), dt.float8_e4m3fn),
        sp((TILE_M, 128), dt.uint8),
        sp((t_dim, O_LORA), dt.bfloat16),
        sp((TILE_M, O_LORA), dt.float8_e4m3fn),
        sp((TILE_M, 32), dt.uint8),
        sp((WINDOW_BYTES,), dt.uint8),
        dt.uint64,
        sp((t_dim, R_DIM, H_DIM), dt.bfloat16),
        sp((t_dim, R_DIM), dt.float32),
        sp((t_dim, R_DIM), dt.float32),
        sp((t_dim, R_DIM, R_DIM), dt.float32),
        sp((OUT_C, K_MHC), dt.float32),
        sp((3,), dt.float32),
        sp((OUT_C,), dt.float32),
        sp((H_DIM,), dt.bfloat16),
        sp((SCRATCH_FLOATS,), dt.float32),
        sp((t_dim, R_DIM, H_DIM), dt.bfloat16),
        sp((t_dim, R_DIM), dt.float32),
        sp((t_dim, R_DIM), dt.float32),
        sp((t_dim, R_DIM, R_DIM), dt.float32),
        sp((t_dim, H_DIM), dt.bfloat16),
        sp((t_dim, H_DIM), dt.float8_e4m3fn),
        sp((t_dim, H_DIM // 32), dt.uint8),
        dt.float32,
        dt.float32,
    ]
    if spec.back_end == BackEndKind.W4A_ONLY:
        return (*base_specs, *((None,) * 6), dt.float32, *((None,) * 7))
    experts = DSPARK_EXPERTS if t_dim == 5 else TARGET_EXPERTS
    routes = DSPARK_ROUTES if t_dim == 5 else TARGET_ROUTES
    slices = spec.fp4_moe.slices
    return (
        *base_specs,
        sp((experts, H_DIM), dt.bfloat16),
        sp((experts,), dt.float32),
        sp((experts,), dt.float32),
        sp((t_dim,), dt.uint8),
        sp((2 * LIVE_K * H_DIM,), dt.uint8),
        sp((2 * LIVE_K * (H_DIM // 32),), dt.uint8),
        dt.float32,
        sp((t_dim, 8 * experts), dt.float32),
        sp((routes,), dt.int64),
        sp((routes,), dt.float32),
        sp((DEDUP_META_I32,), dt.int32),
        sp((t_dim * slices, H_DIM // 2), dt.uint8),
        sp((t_dim * slices, H_DIM // 32), dt.uint8),
        sp((4 * t_dim, N_UP), dt.float32),
    )
