# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See the upstream CANN software repository for the full text of the License.

"""CANNbotDSL trace and AICPU entry for mqsmla_n8_m16.

Adapted from the 12.16 mixed_quant_sparse_flash_mla and metadata sources.
Keep compiler decorators here so importing the public module is CPU-safe.
"""

import threading
from functools import cache
from pathlib import Path
from tempfile import mkdtemp
from types import SimpleNamespace

import cannbotdsl
from cannbotdsl import (
    PIPE,
    CArray,
    Dim,
    MemLoc,
    ProfileSpec,
    Tensor,
    TensorSpec,
    datastruct,
    dtypes,
    from_tensor,
    host,
    is_aic,
    is_aiv,
    make_layout,
)
from cannbotdsl.aicpu import I32, I64, aicpu_kernel, gm_in, gm_out
from cannbotdsl.aicpu import current_raw_stream as current_raw_stream
from cannbotdsl.aicpu.toolchain import compile_aicpu_kernel
from cannbotdsl.buffer import Buffer
from cannbotdsl.lang.constexpr import const_expr, range_constexpr
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.kernel import kernel
from cannbotdsl.lang.vf import vf

from .._internal.sync_contract import MLA_FD_REDUCE_FENCE
from cannbotdsl.ops import reg as rr
from cannbotdsl.ops.arch import get_block_idx, get_subblock_dim, get_subblock_id
from cannbotdsl.ops.cube import set_mmad_direction
from cannbotdsl.ops.matmul import matmul
from cannbotdsl.ops.memcpy import copy_options, mem_copy
from cannbotdsl.ops.scalar import vec_store_bypass
from cannbotdsl.ops.sync import (
    cube_sync_all,
    cube_sync_block_arrive,
    cube_sync_intra_wait,
    global_sync_all,
    onchip_rewind,
    vec_busy_wait,
    vec_sync_all,
    vec_sync_block_arrive,
    vec_sync_block_wait,
    vec_sync_intra_arrive,
)
from cannbotdsl.ring_buffer import RingBuffer
from cannbotdsl.tensor import tile_slice

from .._internal.sync_contract import MLA_ADDR_BAR, MLA_FRONT_ARRIVE
from .qsmla_n8 import (
    _MAX_PA_BLOCK_SIZE,
    AIC_CORE_MAX_NUM,
    FA_BN2_END_INDEX,
    FA_BN2_START_INDEX,
    FA_FIRST_FD_DATA_WORKSPACE_IDX_INDEX,
    FA_M_END_INDEX,
    FA_M_START_INDEX,
    FA_METADATA_SIZE,
    FA_S2_END_INDEX,
    FA_S2_START_INDEX,
    FD_BN2_IDX_INDEX,
    FD_CORE_ENABLE_INDEX,
    FD_M_IDX_INDEX,
    FD_M_START_INDEX,
    FD_METADATA_BASE,
    FD_METADATA_SIZE,
    FD_MS_ELEMS,
    FD_O_ELEMS,
    FD_SLOTS_PER_CORE,
    FD_USED_VEC_NUM_WORD,
    FD_WORKSPACE_IDX_INDEX,
    FD_WORKSPACE_NUM_INDEX,
    FP32_LANES,
    KV_ROW_BYTES_CMP,
    KV_ROW_BYTES_ORI,
    MQSMLA_METADATA_TOTAL_SIZE,
    N1,
    N2,
    TILE_CUBE_M,
    TILE_N,
    TILE_VEC_M,
    WS_BYTES_PER_CORE,
    D,
    _addr_tab_w,
    _md_plan,
)

# Address precomputation preserves logical sparse-column order in both UB paths.
# Dense pages use row addresses; padded pages use 32-byte address units when representable.
_ADDR_VEC_MODES = ("off", "pipe", "local", "local32", "pipe32")


# NZ face stride in BF16 elements; UB padding is skipped by copy-out.
_NZ_ROW = 16
_NZ_PAD_ROWS = 17
_NZ_CHUNK = _NZ_PAD_ROWS * _NZ_ROW
_FD_READY_BASE = FD_USED_VEC_NUM_WORD + 1
_FD_ASYNC_MODE_WORD = FD_USED_VEC_NUM_WORD + 50

# Address-prepass buffers are reclaimed after the block handshake.
# Main-loop and FD reduction buffers reuse UB at separate phases.
_ADDR_COMPACT_BT = 8192
_ADDR_LOCAL_MAX_ROWS = 128
_ADDR_LOCAL_ROWS = 4
_ADDR_LOCAL_ORI_K = 256
_ADDR_LOCAL_CMP_K = 1024
_ADDR_LOCAL_ORI_INDEX_OFFSET = 2 * _ADDR_COMPACT_BT * 4
_ADDR_LOCAL_CMP_INDEX_OFFSET = _ADDR_LOCAL_ORI_INDEX_OFFSET + _ADDR_LOCAL_ROWS * _ADDR_LOCAL_ORI_K * 4
_ADDR_LOCAL_ORI_LENGTH_OFFSET = _ADDR_LOCAL_CMP_INDEX_OFFSET + _ADDR_LOCAL_ROWS * _ADDR_LOCAL_CMP_K * 4
_ADDR_LOCAL_CMP_LENGTH_OFFSET = _ADDR_LOCAL_ORI_LENGTH_OFFSET + 32
_ADDR_LOCAL_INPUT_ELEMS = (_ADDR_LOCAL_CMP_LENGTH_OFFSET + 32) // 4
_ADDR_LOCAL_OUTPUT_ELEMS = _ADDR_LOCAL_ROWS * (_ADDR_LOCAL_ORI_K + _ADDR_LOCAL_CMP_K) // 2
_ADDR_BATCH_ROWS = 16
_ADDR_PIPE_BT = 8192
_ADDR_PIPE_ORI_K = 128
_ADDR_PIPE_CMP_K = 512
# Two 86,016 B input slots pack the page tables to their live widths. Two 40,960 B outputs retain full row widths.
# Total storage is 253,952 B. Small tables fit 16 rows, while maximum widths and K reduce the batch to 7.
_ADDR_PIPE_INPUT_ELEMS = 21504
_ADDR_BATCH_DEPTH = 2

# Empirical prefill reuse threshold per batch; cache hints do not affect math.
_KV_L2_PREFILL_MIN_QUERIES = 128
ROW_BF16_ORI = KV_ROW_BYTES_ORI // 2  # ORI row width in BF16 elements.
SCALE_BF16_OFF_ORI = 256  # ORI scale offset in BF16 elements.
SCALE_BF16_OFF_CMP = 128  # CMP scale offset in BF16 elements.
# FD is selected solely by runtime metadata. Partial O is written directly
# from res_o; reduction storage reuses UB after the global barrier.
_FD_NEG_INF = -1.0e38
_FD_MP_SLOTS = AIC_CORE_MAX_NUM  # One row may span every launched Cube core.

# Dequantized KV is written directly from UB to the shared L1 ring.

# Default ORI offsets; _vec0_body selects the offsets for each pool.
_ROW_BF16 = ROW_BF16_ORI  # Both input pools use the ORI 544-byte UB row stride.
_SCALE_BF16_OFF = SCALE_BF16_OFF_ORI  # ORI scale offset in the shared input layout.

_VL = 128  # BF16 vector width for dequantization.
_TILE_ROWS = 16  # Rows per dequantization subtile and per NZ face.
# Sentinel beyond every valid query index; prevents reads past the final cu_q span.
_ADDR_M_INF = 1 << 40


TILE = 64
D_TILES = D // TILE  # Eight 64-column chunks: QK reduction / PV output.


# Three KV slots include one full NZ query face each. The existing V-to-C
# handoff publishes the matching Q and KV together (432 KiB + 4 KiB for P).
_KV_RING = 3
_KV_HALF_ELEMS = TILE_N // 2 * D
_Q_FACE_ELEMS = TILE_CUBE_M * D
_Q_HALF_D = D // 2
_Q_FACE_COLS = _Q_HALF_D // _NZ_ROW

# Cross-core RingBuffer slots occupy sync ids below 9. The address-table
# publication barrier uses id 9; AIV1's intra-core token is offset by 16.
_AIV1_ID_OFFSET = 16

_KV_NUM_PER_LOOP = 128
_TILE_SIZE = 64
_COMBINE_DIM = _ROW_BF16 * 2

# UB/GM paired-copy source stride is encoded in an unsigned 39-bit field.
_DMA_SOURCE_STRIDE_MAX_BYTES = (1 << 39) - 1

_COMPILED_KERNELS = {}
_COMPILED_KERNEL_LOCK = threading.Lock()

_METADATA_COMPILED = None
_METADATA_LOCK = threading.Lock()


class _MqsmlaMetadataArgs:
    win_len: gm_in(I32)  # [T1] valid ORI lengths.
    cmp_len: gm_in(I32)  # [T1] valid CMP lengths; ignored when has_cmp=0.
    metadata: gm_out(I32)  # Fixed int32[1024] FA/FD layout.
    rows: I32  # T1
    blocks: I32  # AIC launch count, matching workspace capacity.
    has_cmp: I32
    cu_q: gm_in(I32)
    batch: I32
    support_fd: I32


@aicpu_kernel
def _mqsmla_n8_m16_metadata_kernel(a: _MqsmlaMetadataArgs):
    # zeros is an AICPU DSL intrinsic lowered by the compiler.
    fa_m_start = zeros(I64, AIC_CORE_MAX_NUM)  # noqa: F821
    fa_s2_start = zeros(I64, AIC_CORE_MAX_NUM)  # noqa: F821
    fa_m_end = zeros(I64, AIC_CORE_MAX_NUM)  # noqa: F821
    fa_s2_end = zeros(I64, AIC_CORE_MAX_NUM)  # noqa: F821
    fa_first_fd = zeros(I64, AIC_CORE_MAX_NUM)  # noqa: F821
    fd_row = zeros(I64, AIC_CORE_MAX_NUM)  # noqa: F821
    fd_ws = zeros(I64, AIC_CORE_MAX_NUM)  # noqa: F821
    fd_num = zeros(I64, AIC_CORE_MAX_NUM)  # noqa: F821

    return _md_plan(a, fa_m_start, fa_s2_start, fa_m_end, fa_s2_end, fa_first_fd, fd_row, fd_ws, fd_num)


def _metadata_build_directory() -> Path:
    # The AICPU executable needs a real work directory for its own toolchain.
    # These are compiler artifacts, with no Python source loading or rewriting.
    return Path(mkdtemp(prefix="dsv41-mla-metadata-"))


def _get_compiled_metadata():
    """Keep the private interface binary and its directory alive for all graph replays."""
    global _METADATA_COMPILED
    with _METADATA_LOCK:
        if _METADATA_COMPILED is None:
            # Never search the packaged operator's adjacent _aicpu directory.
            directory = _metadata_build_directory()
            _METADATA_COMPILED = compile_aicpu_kernel(
                _mqsmla_n8_m16_metadata_kernel,
                workdir=str(directory),
                launch_mode="interface",
            )
        return _METADATA_COMPILED


def _addr_vec_eligible(ori_kv, ori_bt, ori_idx, cmp_kv, cmp_bt, cmp_idx):
    """Vector addresses require dense physical pages of 64, 128 or 256 rows.

    Mode-specific staging limits are checked by _select_addr_mode.
    """

    def pool_supports_vector_addressing(kv, bt, idx, row_bytes):
        block_size, table_width, index_width = kv.shape[1], bt.shape[1], idx.shape[2]
        if not all(isinstance(n, int) for n in (block_size, table_width, index_width)):
            return False
        return block_size in (64, 128, 256) and kv.stride(0) == block_size * row_bytes

    return pool_supports_vector_addressing(ori_kv, ori_bt, ori_idx, KV_ROW_BYTES_ORI) and (
        cmp_kv is None or pool_supports_vector_addressing(cmp_kv, cmp_bt, cmp_idx, KV_ROW_BYTES_CMP)
    )


def _addr_pipe_view(slot, begin, count):
    root = from_tensor(slot, layout=make_layout((1, _ADDR_PIPE_INPUT_ELEMS)))
    return root[0:1, begin : begin + count]


def _copy_addr_elements_from_gm(ch, gm, elem_off, count):
    mem_copy(
        from_tensor(ch, layout=make_layout((1, count))),
        gm.view(gm.shape[0] * gm.shape[1])[elem_off : elem_off + count,].view(1, count),
    )


def _copy_addr_from_gm(ch, gm, elem_off, burst_bytes):
    count = burst_bytes // 4
    mem_copy(
        from_tensor(ch, layout=make_layout((1, count))),
        gm.view(gm.shape[0] * gm.shape[1])[elem_off : elem_off + count,].view(1, count),
    )


def _i64(gm, *idx):
    raw = gm[idx] if len(idx) > 1 else gm[idx[0]]
    # Extend int32 GM indices to int64 before physical-address multiplication.
    return dtypes.int64(raw)


class Kvcache:
    """Resolve PA_BBND block-table indices to physical pages and row offsets.

    Block-table values are global physical page indices; batch selects the table.
    Runtime page sizes need not be powers of two.
    """

    @jit
    def pa_blk_off(self, gm_block_table, s2_idx, bo_idx, bs):
        # Common page size avoids runtime division; all other sizes remain valid.
        blk = dtypes.int64(0)
        off = dtypes.int64(0)
        if bs == 128:
            blk = s2_idx // 128
            off = s2_idx % 128
        else:
            blk = s2_idx // bs
            off = s2_idx % bs
        return _i64(gm_block_table, bo_idx, blk), off


class Matmul:
    """Read one complete NZ M-face for each QK stage and partition FP32 results by row."""

    def __init__(self, tile_cube_m, tile_vec_m, tile_n):
        self.tile_cube_m = tile_cube_m
        self.tile_vec_m = tile_vec_m
        self.tile_n = tile_n
        self.tile_d = D

        self.kv_channels = [
            RingBuffer(
                MemLoc.L1,
                dtypes.bfloat16,
                make_layout((_KV_HALF_ELEMS + _Q_FACE_ELEMS,)),
                data_format="nd",
                depth=_KV_RING,
            )
        ]
        self.p_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((tile_cube_m, tile_n)), depth=1)
        self.kv_channels.append(
            RingBuffer(
                MemLoc.L1,
                dtypes.bfloat16,
                make_layout((tile_n // 2 * D,)),
                data_format="nd",
                depth=_KV_RING,
            )
        )
        self.l0a = RingBuffer(
            MemLoc.L0A,
            dtypes.bfloat16,
            make_layout((tile_cube_m, 128)),
            depth=4,
            data_format="nz",
            physical_layout=make_layout((8, tile_cube_m // 16, 16, 16), stride=(tile_cube_m * 16, 256, 16, 1)),
        )
        self.l0b = [
            Buffer(
                MemLoc.L0B,
                dtype=dtypes.bfloat16,
                data_format="nz",
                layout=make_layout((tile_n, 64)),
                physical_layout=make_layout((4, tile_n // 16, 16, 16), stride=(tile_n * 16, 256, 16, 1)),
            )
            for _ in range(4)
        ]
        self.l0c_pv = [Buffer(MemLoc.L0C, dtypes.float32, make_layout((tile_cube_m, TILE))) for _ in range(8)]
        self.l0c_qk = Buffer(MemLoc.L0C, dtypes.float32, make_layout((tile_cube_m, tile_n)))

    @jit
    def bmm1_fanout_q(self, kv_lower_rows_l1, kv_upper_rows_l1):
        set_mmad_direction("m")
        # The lower KV slot carries a complete [16,512] NZ query after its KV data.
        q_l1 = from_tensor(
            kv_lower_rows_l1,
            layout=make_layout((self.tile_cube_m, D)),
            offset=_KV_HALF_ELEMS * 2,
            data_format="nz",
        )
        for col in range_constexpr(D_TILES):
            a_raw = self.l0a.next_write()
            a_slot = from_tensor(a_raw, layout=make_layout((self.tile_cube_m, TILE)), data_format="nz")
            mem_copy(a_slot, tile_slice(q_l1, (self.tile_cube_m, TILE), (0, col)))
            b_slot = from_tensor(
                self.l0b[col % 4],
                layout=make_layout((self.tile_n, 64)),
                data_format="nz",
            )
            mem_copy(
                tile_slice(b_slot, (self.tile_n // 2, 64), (0, 0)),
                tile_slice(
                    from_tensor(
                        kv_lower_rows_l1,
                        layout=make_layout((self.tile_n // 2, D)),
                        data_format="nz",
                    ),
                    (self.tile_n // 2, 64),
                    (0, col),
                ),
            )
            mem_copy(
                tile_slice(b_slot, (self.tile_n // 2, 64), (1, 0)),
                tile_slice(
                    from_tensor(
                        kv_upper_rows_l1,
                        layout=make_layout((self.tile_n // 2, D)),
                        data_format="nz",
                    ),
                    (self.tile_n // 2, 64),
                    (0, col),
                ),
            )
            matmul(
                self.l0c_qk,
                a_slot,
                b_slot,
                init=(col == 0),
                unit_flag=3 if col == 7 else 2,
            )

    def store_s(self, buf_score):
        mem_copy(buf_score, self.l0c_qk.partition(dim=0), options=copy_options(unit_flag=3))

    @jit
    def compute_pv_fanout(self, p_l1, results, kv_lower_rows_l1, kv_upper_rows_l1, is_first):
        set_mmad_direction("n")
        a_slot = self.l0a.next_write()
        for col in range_constexpr(8):
            b_slot = from_tensor(
                self.l0b[col % 4],
                layout=make_layout((64, self.tile_n)),
                data_format="nz",
            )
            mem_copy(
                from_tensor(
                    b_slot,
                    layout=make_layout((64, self.tile_n // 2)),
                    offset=0,
                    data_format="nz",
                ),
                tile_slice(
                    from_tensor(
                        kv_lower_rows_l1,
                        layout=make_layout((self.tile_n // 2, D)),
                        data_format="nz",
                    ),
                    (self.tile_n // 2, 64),
                    (0, col),
                ).permute(1, 0),
            )
            mem_copy(
                from_tensor(
                    b_slot,
                    layout=make_layout((64, self.tile_n // 2)),
                    offset=64 * (self.tile_n // 2) * 2,
                    data_format="nz",
                ),
                tile_slice(
                    from_tensor(
                        kv_upper_rows_l1,
                        layout=make_layout((self.tile_n // 2, D)),
                        data_format="nz",
                    ),
                    (self.tile_n // 2, 64),
                    (0, col),
                ).permute(1, 0),
            )
            if const_expr(col == 0):
                mem_copy(a_slot, p_l1)
            matmul(self.l0c_pv[col], a_slot, b_slot, init=True, unit_flag=0)
            acc_target, pv_target = results[(col // 4) * 2], results[(col // 4) * 2 + 1]
            if is_first == 1:
                mem_copy(
                    tile_slice(acc_target, (self.tile_vec_m, 64), (0, col % 4)),
                    self.l0c_pv[col].partition(dim=0),
                    options=copy_options(unit_flag=0),
                )
            else:
                mem_copy(
                    tile_slice(pv_target, (self.tile_vec_m, 64), (0, col % 4)),
                    self.l0c_pv[col].partition(dim=0),
                    options=copy_options(unit_flag=0),
                )


class Vector:
    """Compute online softmax and output accumulation for eight physical heads per AIV.

    For old state (m,l,o) and scaled scores s:
      m_new = max(m, max(s)); alpha = exp(m-m_new); p = exp(s-m_new).
      l_new = alpha*l + sum(p); o_new = alpha*o + BF16(p) @ KV.
    Only valid columns contribute to max, exponent/P and denominator.
    Sinks seed (m=sink,l=1,o=0) without a value contribution. Final output is
    BF16(o/l), with LSE=log(l)+m. A zero sink still contributes exp(0)=1.
    Double-buffer max/sum by nonempty query and alpha by tick. The two output
    halves serve consecutive queries, with copy completion before reuse.
    """

    def __init__(self, tile_vec_m, tile_n, tile_d, subblock_idx, cache_cmp_l2):
        self.tile_vec_m = tile_vec_m
        self.tile_n = tile_n
        self.tile_d = tile_d
        self.subblock_idx = subblock_idx
        self._cache_cmp_l2 = cache_cmp_l2

        # Every unmasked vload/vstore needs a full register, even though only
        # the first 2 * tile_vec_m interleaved lanes hold online state.
        self.sm_max_tb = [Buffer(MemLoc.UB, dtypes.float32, make_layout((FP32_LANES,))) for _ in range(2)]
        self.sm_sum_tb = [Buffer(MemLoc.UB, dtypes.float32, make_layout((FP32_LANES,))) for _ in range(2)]
        self.sm_exp_tb = [Buffer(MemLoc.UB, dtypes.float32, make_layout((FP32_LANES,))) for _ in range(2)]
        # Partial weights are needed only after the main-loop rewind.
        self.fd_mp_tb = []

        self.lse_ub = Buffer(MemLoc.UB, dtypes.float32, make_layout((FP32_LANES,)))
        # Main-loop output views are bound independently for each 256-column half.

        self.sinks_ub = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, FP32_LANES)))

    def bind_result(self, results):
        self.result_views = results
        self.out_halves = [
            from_tensor(
                results[half * 2 + 1],
                dtypes.bfloat16,
                layout=make_layout((self.tile_vec_m, 256), stride=(512, 1)),
            )
            for half in range(2)
        ]

    @jit
    def softmax_rest_full(
        self,
        job,
        tile,
        scale,
        first,
        all_valid,
        buf_score,
        buf_p,
        valid_tile_kv_rows,
        has_sink,
    ):
        sm_max = self.sm_max_tb[job % 2]
        sm_sum = self.sm_sum_tb[job % 2]
        sm_exp = self.sm_exp_tb[tile % 2]
        # VF softmax: reduce QK scores, update online state and pack BF16 P in NZ order.
        with vf(mode="simd"):
            mask = rr.full_mask(elem_bits=32)
            mask16 = rr.full_mask(elem_bits=16)
            # Keep two FP32 copies per head for the interleaved online softmax state.
            two_lanes, _ = rr.update_mask(2, elem_bits=32)
            softmax_state_offset = 0
            if const_expr(first and has_sink):
                sink = rr.vload(self.sinks_ub)
                neg_inf = rr.veqs(rr.vreinterpret(sink, dtypes.uint32), 0xFF800000, mask=mask)
                pos_inf = rr.veqs(rr.vreinterpret(sink, dtypes.uint32), 0x7F800000, mask=mask)
                unscaled_sink_reg = rr.vmuls(sink, 1.0 / scale, mask=mask)
                unscaled_sink_reg = rr.vdups(
                    (-3.4028234663852886e38),
                    dtypes.float32,
                    mask=neg_inf,
                    mode="merging",
                    merge=unscaled_sink_reg,
                )
                unscaled_sink_reg = rr.vdups(
                    3.4028234663852886e38,
                    dtypes.float32,
                    mask=pos_inf,
                    mode="merging",
                    merge=unscaled_sink_reg,
                )
                replicated, unused = rr.vinterleave(unscaled_sink_reg, unscaled_sink_reg)
                rr.vstore(sm_max, softmax_state_offset, replicated, mask)
                initial_sum = rr.vdups(1.0, dtypes.float32)
                initial_sum = rr.vdups(0.0, dtypes.float32, mask=neg_inf, mode="merging", merge=initial_sum)
                replicated, unused = rr.vinterleave(initial_sum, initial_sum)
                rr.vstore(sm_sum, softmax_state_offset, replicated, mask)
                # Order these state stores before the following state loads.
                rr.vmem_bar("vst_vld")
            if const_expr(not first or has_sink):
                old_max = rr.vload(sm_max, softmax_state_offset)
                rr.vmem_bar("vld_vst")
                old_sum = rr.vload(sm_sum, softmax_state_offset)
                old_max = rr.vmuls(old_max, scale, mask=mask)

            neg_inf_reg = rr.vreinterpret(rr.vdups(0xFF800000, dtypes.uint32), dtypes.float32)
            if const_expr(not all_valid):
                even_index_reg = rr.vmuls(rr.varange(0, dtypes.int32), 2, mask=mask)
                odd_index_reg = rr.vadds(even_index_reg, 1, mask=mask)
                invalid_even = rr.vges(even_index_reg, dtypes.int32(valid_tile_kv_rows), mask=mask)
                invalid_odd = rr.vges(odd_index_reg, dtypes.int32(valid_tile_kv_rows), mask=mask)
            max_cursor = rr.vsqueeze_and_storeunalign_init(sm_max)
            # Explicit int32 loop values select the VF scalar ABI.
            for query_head_row in cannbotdsl.range(
                dtypes.int32(0),
                dtypes.int32(self.tile_vec_m),
                dtypes.int32(1),
                unroll=1,
            ):
                score_even_reg, score_odd_reg = rr.vload_deinterleave(buf_score, query_head_row * TILE_N)
                if const_expr(not all_valid):
                    score_even_reg = rr.vselect(neg_inf_reg, score_even_reg, cond_mask=invalid_even)
                    score_odd_reg = rr.vselect(neg_inf_reg, score_odd_reg, cond_mask=invalid_odd)
                row_max_reg = rr.vmax(
                    rr.vreduce_max(score_even_reg, mask=mask),
                    rr.vreduce_max(score_odd_reg, mask=mask),
                    mask=mask,
                )
                row_max_reg = rr.vdup(row_max_reg, mask=mask)
                if const_expr(first and not has_sink):
                    prior_max_reg = rr.vdups((-3.4028234663852886e38), dtypes.float32)
                else:
                    prior_max_reg = rr.vload_broadcast(sm_max, softmax_state_offset + 2 * query_head_row)
                row_max_reg = rr.vmax(row_max_reg, prior_max_reg, mask=mask)
                rr.vsqueeze_and_storeunalign(sm_max, softmax_state_offset, row_max_reg, max_cursor, mask=two_lanes)
            rr.vsqueeze_and_storeunalign_finalize(sm_max, softmax_state_offset, max_cursor)
            rr.vmem_bar("vst_vld")
            if const_expr(not first or has_sink):
                row_max_reg = rr.vmuls(
                    rr.vload(sm_max, softmax_state_offset),
                    scale,
                    mask=mask,
                )
                rescale_factor_reg = rr.vexp_sub(old_max, row_max_reg, mask=mask)
                rr.vstore(
                    sm_exp,
                    0,
                    rescale_factor_reg,
                    mask,
                )
            sum_cursor = rr.vsqueeze_and_storeunalign_init(sm_sum)
            for query_head_row in cannbotdsl.range(
                dtypes.int32(0),
                dtypes.int32(self.tile_vec_m),
                dtypes.int32(1),
                unroll=1,
            ):
                score_even_reg, score_odd_reg = rr.vload_deinterleave(buf_score, query_head_row * TILE_N)
                if const_expr(not all_valid):
                    score_even_reg = rr.vselect(neg_inf_reg, score_even_reg, cond_mask=invalid_even)
                    score_odd_reg = rr.vselect(neg_inf_reg, score_odd_reg, cond_mask=invalid_odd)
                row_max_reg = rr.vmuls(
                    rr.vload_broadcast(sm_max, softmax_state_offset + 2 * query_head_row),
                    scale,
                    mask=mask,
                )
                exp_even_reg = rr.vexp_sub(rr.vmuls(score_even_reg, scale, mask=mask), row_max_reg, mask=mask)
                exp_odd_reg = rr.vexp_sub(rr.vmuls(score_odd_reg, scale, mask=mask), row_max_reg, mask=mask)
                row_sum_reg = rr.vadd(
                    rr.vreduce_sum(exp_even_reg, mask=mask),
                    rr.vreduce_sum(exp_odd_reg, mask=mask),
                    mask=mask,
                )
                row_sum_reg = rr.vdup(row_sum_reg, mask=mask)
                rr.vsqueeze_and_storeunalign(sm_sum, softmax_state_offset, row_sum_reg, sum_cursor, mask=two_lanes)
                p_even_reg = rr.vcast(
                    exp_even_reg,
                    dtypes.bfloat16,
                    mask=mask,
                    rounding="rn",
                    reg_layout=rr.RegLayout.ZERO,
                )
                p_odd_reg = rr.vcast(
                    exp_odd_reg,
                    dtypes.bfloat16,
                    mask=mask,
                    rounding="rn",
                    reg_layout=rr.RegLayout.ONE,
                )
                packed_p_reg = rr.vadd(p_even_reg, p_odd_reg, mask=mask16)
                rr.vstore_strided(
                    buf_p,
                    query_head_row * _NZ_ROW,
                    packed_p_reg,
                    mask16,
                    block_stride=self.tile_vec_m + 1,
                    repeat_stride=0,
                )
            rr.vsqueeze_and_storeunalign_finalize(sm_sum, softmax_state_offset, sum_cursor)
            if const_expr(not first or has_sink):
                rr.vmem_bar("vst_vld")
                row_sum_reg = rr.vmadd(
                    old_sum,
                    rescale_factor_reg,
                    rr.vload(sm_sum, softmax_state_offset),
                    mask=mask,
                )
                rr.vstore(sm_sum, softmax_state_offset, row_sum_reg, mask)

    @jit
    def finalize_softmax_state(self, sum_idx: int, scale):
        # Compact duplicated head state; retain scaled max/sum for FD and LSE.
        sm_max = self.sm_max_tb[sum_idx]
        sm_sum = self.sm_sum_tb[sum_idx]
        with vf(mode="simd"):
            mask, _ = rr.update_mask(self.tile_vec_m, elem_bits=32)
            maximum = rr.vload(sm_max, 0)
            total = rr.vload(sm_sum, 0)
            maximum, unused = rr.vdeinterleave(maximum, maximum)
            total, unused = rr.vdeinterleave(total, total)
            rr.vstore(sm_max, 0, rr.vmuls(maximum, scale, mask=mask), mask)
            rr.vstore(sm_sum, 0, total, mask)
            rr.vmem_bar("vst_vld")

    @jit
    def update_o(self, half, first, last, exp_idx: int, sum_idx: int, pack_output=False):
        sm_exp = self.sm_exp_tb[exp_idx]
        sm_sum = self.sm_sum_tb[sum_idx]
        accumulator = self.result_views[half * 2]
        partial = self.result_views[half * 2 + 1]
        out = self.out_halves[half]
        with vf(mode="simd"):
            mask = rr.full_mask(elem_bits=32)
            for row in range(self.tile_vec_m):
                alpha = rr.vdups(1.0, dtypes.float32)
                denorm = rr.vdups(1.0, dtypes.float32)
                if const_expr(not first):
                    alpha = rr.vload_broadcast(sm_exp, row * 2)
                if const_expr(last):
                    denorm = rr.vdiv(
                        rr.vdups(1.0, dtypes.float32),
                        rr.vload_broadcast(sm_sum, row),
                        mask=mask,
                    )
                for col in range_constexpr(4):
                    offset = row * 256 + col * 64
                    if const_expr(first):
                        value = rr.vload(accumulator, offset)
                    else:
                        value = rr.vload(partial, offset)
                        old = rr.vmul(rr.vload(accumulator, offset), alpha, mask=mask)
                        value = rr.vadd(old, value, mask=mask)
                    if const_expr(last):
                        value = rr.vmul(value, denorm, mask=mask)
                    if const_expr(pack_output):
                        packed = rr.vcast(value, dtypes.bfloat16, mask=mask, rounding="rn")
                        rr.vstore_pack(
                            out,
                            row * 512 + col * 64,
                            packed,
                            mask,
                            pack_mode=rr.PackMode.B32_TO_B16,
                        )
                    else:
                        rr.vstore(accumulator, offset, value, mask)

    def finalize_o(self, o_tile_gm, half, sum_idx: int, lse_gm=None, lse_base=None):
        # Copy each completed half immediately. The output RingBuffer owns the
        # V-to-MTE3 dependency and protects this alias from the next PV write.
        if const_expr(half == 0 and lse_gm is not None):
            self._finalize_lse_vf(lse_gm, lse_base, sum_idx)
        mem_copy(
            tile_slice(o_tile_gm, (N1, 256), (0, half)),
            self.out_halves[half],
            options=copy_options(l2_cache_ctl=0 if self._cache_cmp_l2 else 4),
        )

    @jit
    def finalize_empty(self, o_tile_gm, lse_gm=None, lse_base=None):
        # Empty rows produce O=0 and LSE=sink through a separate zero buffer.
        empty_out = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((1, self.tile_d)))
        with vf(mode="simd"):
            full, _ = rr.update_mask(128, elem_bits=16)
            zero = rr.vdups(0.0, dtypes.bfloat16, mask=full)
            for col in range(0, self.tile_d, 128):
                rr.vstore(empty_out, col, zero, full)
        for row in range(self.tile_vec_m):
            mem_copy(tile_slice(o_tile_gm, (1, self.tile_d), (row, 0)), empty_out)
        if const_expr(lse_gm is not None):
            # AIV0 already staged the eight sinks for this launch.
            with vf(mode="simd"):
                mask, _ = rr.update_mask(self.tile_vec_m, elem_bits=32)
                rr.vstore(self.lse_ub, 0, rr.vload(self.sinks_ub, 0), mask)
            mem_copy(
                tile_slice(lse_gm, (self.tile_vec_m,), (lse_base,)),
                from_tensor(self.lse_ub, layout=make_layout((self.tile_vec_m,))),
            )

    # Keep each FD VF in a separate JIT method: register/mask locals must not
    # become loop-carried scalar values in a surrounding runtime loop.

    @jit
    def stage_partial(self, fd_o, fd_ms, slot, sum_idx: int):
        # Stage the normalized FP32 partial O and its max/sum for this AIV.
        # The caller normalizes O with update_o before staging.
        # FD uses physical [slots,16,512] O and [slots,2,16] statistics.
        # Only the lower eight lanes of each plane are live.
        sub = self.subblock_idx
        for half in range_constexpr(2):
            mem_copy(
                tile_slice(
                    fd_o,
                    (self.tile_vec_m, 256),
                    (slot * (TILE_CUBE_M // self.tile_vec_m) + sub, half),
                ),
                self.result_views[half * 2],
            )
        self._fd_ms_to_ub(0, sum_idx)
        mem_copy(
            tile_slice(
                fd_ms,
                (self.tile_vec_m,),
                (slot * (FD_MS_ELEMS // self.tile_vec_m) + sub,),
            ),
            from_tensor(self.lse_ub, layout=make_layout((self.tile_vec_m,))),
        )
        self._fd_ms_to_ub(1, sum_idx)
        mem_copy(
            tile_slice(
                fd_ms,
                (self.tile_vec_m,),
                (slot * (FD_MS_ELEMS // self.tile_vec_m) + (TILE_CUBE_M // self.tile_vec_m) + sub,),
            ),
            from_tensor(self.lse_ub, layout=make_layout((self.tile_vec_m,))),
        )

    @jit
    def decode_head(self, fd_o, fd_ms, out_gm, row, head, parts, first):
        # Eight AIVs per query read disjoint heads across the live stages.
        # Slot stride is sixteen physical heads, of which only eight are live.
        offset = first * FD_MS_ELEMS
        src_ms = fd_ms[offset : offset + parts * FD_MS_ELEMS,].view(2 * parts, TILE_CUBE_M)
        dst_ms = self.fd_ms_ub.next_write()
        mem_copy(dst_ms[0 : 2 * parts, 0:N1], src_ms[0 : 2 * parts, 0:N1])
        src_o = fd_o[first * TILE_CUBE_M : (first + parts) * TILE_CUBE_M, 0:D].view(parts, TILE_CUBE_M * D)
        dst_o = self.fd_ub.next_write()
        mem_copy(dst_o[0:parts, 0:D], src_o[0:parts, head * D : head * D + D])
        ms = self.fd_ms_ub.next_read()
        values = self.fd_ub.next_read()
        if parts == 5:
            self._merge_decode(ms, values, head, 5)
        elif parts == 4:
            self._merge_decode(ms, values, head, 4)
        elif parts == 3:
            self._merge_decode(ms, values, head, 3)
        else:
            self._merge_decode(ms, values, head, 2)
        mem_copy(tile_slice(out_gm, (1, D), (row * N1 + head, 0)), self.out_view[0:1, 0:D])

    @jit
    def _merge_decode(self, ms, values, head, parts: cannbotdsl.Constexpr[int]):
        h = dtypes.int32(head)
        with vf(mode="simd"):
            mask = rr.full_mask(elem_bits=32)
            peak = rr.vdups(_FD_NEG_INF, dtypes.float32, mask=mask)
            for p in range_constexpr(parts):
                peak = rr.vmax(peak, rr.vload_broadcast(ms, h + p * FD_MS_ELEMS), mask=mask)
            total = rr.vdups(0.0, dtypes.float32, mask=mask)
            weights = []
            for p in range_constexpr(parts):
                maximum = rr.vload_broadcast(ms, h + p * FD_MS_ELEMS)
                denom = rr.vload_broadcast(ms, h + p * FD_MS_ELEMS + TILE_CUBE_M)
                weight = rr.vmul(denom, rr.vexp_sub(maximum, peak, mask=mask), mask=mask)
                weights.append(weight)
                total = rr.vadd(total, weight, mask=mask)
            ratios = []
            for p in range_constexpr(parts):
                ratios.append(rr.vdiv(weights[p], total, mask=mask))
            for off in range(0, D, FP32_LANES):
                x = rr.vmul(rr.vload(values, off), ratios[0], mask=mask)
                for p in range_constexpr(parts - 1):
                    x = rr.vmadd(rr.vload(values, off + (p + 1) * D), ratios[p + 1], x, mask=mask)
                y = rr.vcast(x, dtypes.bfloat16, mask=mask)
                rr.vstore_pack(self.out_view, off, y, mask, pack_mode=rr.PackMode.B32_TO_B16)

    @jit
    def fd_reduce(self, fd_o, fd_ms, fd_ub, out_gm, lse_gm, row, slot0, k, h0):
        # Reduce k normalized partials for the live heads beginning at h0.
        # M = max(m_p); t_p = exp(m_p-M)*s_p; G = sum(t_p).
        # O = sum((t_p/G)*O_p); LSE = M + log(G).
        # Accumulate in metadata slot order for deterministic reassociation.
        # After the barrier, reuse main-loop UB for max/sum and the output accumulator.
        # weights remain in registers; res_o accumulates, fd_ub receives O parts.
        sub = h0 // self.tile_vec_m
        self._fd_init_acc()
        ms_offset = slot0 * FD_MS_ELEMS
        ms_count = k * FD_MS_ELEMS
        # Fetch only the live 32-byte portion of each max and sum plane.
        # Preserve the physical pitch in UB for the vector loads below.
        ms_source = fd_ms[ms_offset : ms_offset + ms_count,].view(2 * k, TILE_CUBE_M)
        ms_target = self.fd_ms_ub.next_write()
        mem_copy(ms_target[0 : 2 * k, 0:N1], ms_source[0 : 2 * k, 0:N1])
        ms_buf = self.fd_ms_ub.next_read()
        for p in range(k):
            self._fd_acc_max_save(p, ms_buf)
        for p in range(k):
            self._fd_acc_sum(p, ms_buf)
        # Optionally store LSE = M + log(G).
        if const_expr(lse_gm is not None):
            self._fd_lse_to_ub(self.lse_ub.next_write())
            mem_copy(
                tile_slice(lse_gm, (self.tile_vec_m,), (row,)),
                from_tensor(self.lse_ub.next_read(), layout=make_layout((self.tile_vec_m,))),
            )
        # Accumulate normalized partials using cached weights t_p/G.
        mem_copy(
            fd_ub.next_write(),
            tile_slice(
                fd_o,
                (self.tile_vec_m, self.tile_d),
                (slot0 * (TILE_CUBE_M // self.tile_vec_m) + sub, 0),
            ),
        )
        self._fd_acc_full(fd_ub.next_read(), 0, True)
        for p in range(1, k):
            mem_copy(
                fd_ub.next_write(),
                tile_slice(
                    fd_o,
                    (self.tile_vec_m, self.tile_d),
                    ((slot0 + p) * (TILE_CUBE_M // self.tile_vec_m) + sub, 0),
                ),
            )
            self._fd_acc_full(fd_ub.next_read(), p, False)
        # Cast in place and publish a single logical row.
        # The pre-reduction barrier drained old MTE3 operations; the following
        # V-to-MTE3 dependency still protects this newly computed output.
        self._cast_output()
        mem_copy(
            tile_slice(
                out_gm,
                (self.tile_vec_m, self.tile_d),
                (row, 0),
            ),
            self.out_view,
        )

    @jit
    def _finalize_lse_vf(self, lse_gm, lse_base, sum_idx: int):
        # LSE = log(sum) + max; the framework tracks Buffer V-to-MTE3 accesses.
        sm_max_buf = self.sm_max_tb[sum_idx]
        sm_sum_buf = self.sm_sum_tb[sum_idx]
        with vf(mode="simd"):
            mask, _ = rr.update_mask(self.tile_vec_m, elem_bits=32)
            total = rr.vload(sm_sum_buf, 0)
            maximum = rr.vload(sm_max_buf, 0)
            rr.vstore(
                self.lse_ub,
                0,
                rr.vadd(rr.vlog(total, mask=mask), maximum, mask=mask),
                mask,
            )
        mem_copy(
            tile_slice(lse_gm, (self.tile_vec_m,), (lse_base,)),
            from_tensor(self.lse_ub, layout=make_layout((self.tile_vec_m,))),
        )

    @jit
    def _cast_output(self):
        # Cast FP32 res_o in place to the first 8 KiB BF16 output view.
        # Each 64-element read precedes its packed write; that write ends before
        # the next unread FP32 chunk, preserving forward traversal safety.
        with vf(mode="simd"):
            full = rr.full_mask()
            for offset in range(0, self.tile_vec_m * self.tile_d, 64):
                value = rr.vload(self.res_o, offset)
                result = rr.vcast(value, dtypes.bfloat16, mask=full)
                rr.vstore_pack(
                    self.out_view,
                    offset,
                    result,
                    full,
                    pack_mode=rr.PackMode.B32_TO_B16,
                )

    @jit
    def _fd_ms_to_ub(self, which: int, sum_idx: int):
        # Copy max (which=0) or sum (which=1) to the LSE staging buffer.
        if const_expr(which == 0):
            buf = self.sm_max_tb[sum_idx]
        else:
            buf = self.sm_sum_tb[sum_idx]
        with vf(mode="simd"):
            rowmask, _ = rr.update_mask(self.tile_vec_m, elem_bits=32)
            rr.vstore(self.lse_ub, 0, rr.vload(buf, 0), rowmask)

    @jit
    def _fd_init_acc(self):
        with vf(mode="simd"):
            rowmask, _ = rr.update_mask(self.tile_vec_m, elem_bits=32)
            rr.vstore(
                self.sm_max_tb[0],
                0,
                rr.vdups(_FD_NEG_INF, dtypes.float32, mask=rowmask),
                rowmask,
            )
            rr.vstore(
                self.sm_sum_tb[0],
                0,
                rr.vdups(0.0, dtypes.float32, mask=rowmask),
                rowmask,
            )
            rr.vmem_bar("vst_vld")

    @jit
    def _fd_acc_max_save(self, p: int, lse_buf):
        # Cache m_p and accumulate the global maximum; the next pass reuses
        # the same weight slot for t_p = s_p * exp(m_p - M).
        mp_buf = tile_slice(self.fd_mp_tb, (1, FP32_LANES), (p, 0))
        with vf(mode="simd"):
            rowmask, _ = rr.update_mask(self.tile_vec_m, elem_bits=32)
            mp = rr.vload(lse_buf, p * FD_MS_ELEMS + self.subblock_idx * self.tile_vec_m + 0)
            nm = rr.vmax(rr.vload(self.sm_max_tb[0], 0), mp, mask=rowmask)
            rr.vstore(self.sm_max_tb[0], 0, nm, rowmask)
            rr.vstore(mp_buf, 0, mp, rowmask)
            rr.vmem_bar("vst_vld")

    @jit
    def _fd_acc_sum(self, p: int, lse_buf):
        # Bulk max/sum landing: t_p = s_p·exp(m_p−M); G += t_p. Cache t_p.
        # Reuse cached m_p for t_p, then form t_p/G during output accumulation.
        mp_buf = tile_slice(self.fd_mp_tb, (1, FP32_LANES), (p, 0))
        with vf(mode="simd"):
            rowmask, _ = rr.update_mask(self.tile_vec_m, elem_bits=32)
            e = rr.vexp_sub(rr.vload(mp_buf, 0), rr.vload(self.sm_max_tb[0], 0), mask=rowmask)
            t = rr.vmul(
                rr.vload(lse_buf, p * FD_MS_ELEMS + self.subblock_idx * self.tile_vec_m + TILE_CUBE_M),
                e,
                mask=rowmask,
            )
            acc = rr.vadd(rr.vload(self.sm_sum_tb[0], 0), t, mask=rowmask)
            rr.vstore(self.sm_sum_tb[0], 0, acc, rowmask)
            rr.vstore(mp_buf, 0, t, rowmask)
            rr.vmem_bar("vst_vld")

    @jit
    def _fd_lse_to_ub(self, lse_buf):
        # lse_ub ← M + log(G)
        with vf(mode="simd"):
            rowmask, _ = rr.update_mask(self.tile_vec_m, elem_bits=32)
            lse = rr.vadd(
                rr.vlog(rr.vload(self.sm_sum_tb[0], 0), mask=rowmask),
                rr.vload(self.sm_max_tb[0], 0),
                mask=rowmask,
            )
            rr.vstore(lse_buf, 0, lse, rowmask)

    @jit
    def _fd_acc_full(self, fd_ub, p: int, first: cannbotdsl.Constexpr[bool]):
        # Compute each head weight in registers while consuming partial O.
        # Part zero initializes the accumulator; later parts retain slot order.
        mp_buf = tile_slice(self.fd_mp_tb, (1, FP32_LANES), (p, 0))
        with vf(mode="simd"):
            full = rr.full_mask()
            for r in range(self.tile_vec_m):
                wb = rr.vdiv(
                    rr.vload_broadcast(mp_buf, r),
                    rr.vload_broadcast(self.sm_sum_tb[0], r),
                    mask=full,
                )
                for col in range(0, self.tile_d, 2048 // 32):
                    off = r * self.tile_d + col
                    cur = rr.vload(fd_ub, off)
                    if const_expr(first):
                        value = rr.vmul(cur, wb, mask=full)
                    else:
                        pre = rr.vload(self.res_o, off)
                        value = rr.vmadd(cur, wb, pre, mask=full)
                    rr.vstore(self.res_o, off, value, full)
            rr.vmem_bar("vst_vld")

    def _setup_fd_reduce_buffers(self):
        # After the global barrier, reuse main-loop UB for one full partial O,
        # an FP32 accumulator, all max/sum rows and up to 36 partial weights.
        # Main-loop allocations and reduction allocations are not simultaneous.
        self.fd_ub = RingBuffer(
            MemLoc.UB,
            dtypes.float32,
            make_layout((self.tile_vec_m, self.tile_d)),
            depth=1,
        )
        # Reserve a full register beyond the last plane for unmasked vload.
        self.fd_ms_ub = RingBuffer(
            MemLoc.UB, dtypes.float32, make_layout((2 * _FD_MP_SLOTS + FP32_LANES // TILE_CUBE_M, TILE_CUBE_M)), depth=1
        )
        self.res_o = Buffer(MemLoc.UB, dtypes.float32, make_layout((self.tile_vec_m, self.tile_d)))
        self.out_view = from_tensor(
            self.res_o,
            dtypes.bfloat16,
            layout=make_layout((self.tile_vec_m, self.tile_d)),
        )
        self.lse_ub = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((FP32_LANES, 1)), depth=1)
        self.sm_max_tb[0] = Buffer(MemLoc.UB, dtypes.float32, make_layout((FP32_LANES, 1)))
        self.sm_sum_tb[0] = Buffer(MemLoc.UB, dtypes.float32, make_layout((FP32_LANES, 1)))
        self.fd_mp_tb = Buffer(MemLoc.UB, dtypes.float32, make_layout((_FD_MP_SLOTS, FP32_LANES)))


@datastruct
class PipelineRingState:
    clock: CArray[dtypes.int64, 1]
    metadata: CArray[dtypes.int64, 64]


class SlotMajorDelayLineGroup:
    def __init__(self):
        self.state = PipelineRingState(clock=[0], metadata=[0] * 64)
        self.fields = ("m", "n", "t", "last", "first", "sum_slot", "valid", "ori_tiles")

    def push(self, **kwargs):
        metadata_slot_offset = self.state.clock[0] % 8 * 8
        for i, field in enumerate(self.fields):
            self.state.metadata[metadata_slot_offset + i] = dtypes.int64(kwargs[field])

    def tap(self, lag):
        metadata_slot_offset = (self.state.clock[0] + 8 - lag) % 8 * 8
        return SimpleNamespace(
            **{field: self.state.metadata[metadata_slot_offset + i] for i, field in enumerate(self.fields)}
        )

    def advance(self):
        self.state.clock[0] = (self.state.clock[0] + 1) % 8


class MqsmlaN8M16Kernel:
    """Device attention pipeline; tensor views and launch live in _run_mqsmla_n8_m16."""

    def __init__(self, tile_cube_m, tile_vec_m, tile_n, has_cmp=False, addr_mode="off", cache_cmp_l2=True):
        self.tile_cube_m = tile_cube_m
        self.tile_vec_m = tile_vec_m
        self.tile_n = tile_n
        self.tile_d = D
        self.has_cmp = has_cmp
        self._is_compact = addr_mode == "compact32"
        self._is_decode = addr_mode in ("decode", "decode32", "compact32")
        self._has_pair_padding = self._is_decode or addr_mode == "swa32"
        self._addressing = ("local" if addr_mode == "decode" else "local32") if self._has_pair_padding else addr_mode
        self._cache_cmp_l2 = cache_cmp_l2
        # Cross-core chains: QK (AIC to AIV, depth 1), P (AIV to AIC, depth 1),
        # and PV (AIC to AIV, depth 1). UB shapes cover one AIV; P covers both halves.

        self.block_idx = get_block_idx()
        self.subblock_idx = get_subblock_id()

        self.matmul = Matmul(tile_cube_m, tile_vec_m, tile_n)
        self.p_l1 = self.matmul.p_l1
        self.kvcache = Kvcache()

    @jit
    def __call__(
        self,
        out_gm: Tensor,
        q_gm: Tensor,
        sinks_gm: Tensor,
        pa_phys_gm: Tensor = None,
        pa_bt_gm: Tensor = None,
        ws_gm: Tensor = None,
        pa_phys_cmp_gm: Tensor = None,
        pa_bt_cmp_gm: Tensor = None,
        cmp_idx_gm: Tensor = None,
        ori_idx_gm: Tensor = None,
        cu_seqlens_q: Tensor = None,
        softmax_lse: Tensor = None,
        ori_topk_length: Tensor = None,
        cmp_topk_length: Tensor = None,
        metadata_gm: Tensor = None,
        softmax_scale: dtypes.float32 = 1.0,
        batch_consistency: dtypes.int32 = 0,
        addr_ws_gm: Tensor = None,
        wait_projection: cannbotdsl.Constexpr[bool] = False,
    ):
        # Workspace capacity determines the launch grid and FD slot count.
        self._b_rt = cu_seqlens_q.shape[1] - 1
        self._scale = softmax_scale
        self._batch_consistency = batch_consistency
        self._ori_page_stride = pa_phys_gm.stride[0]
        self._pa_bs_rt = pa_phys_gm.shape[1]
        if const_expr(self.has_cmp):
            self._cmp_page_stride = pa_phys_cmp_gm.stride[0]
            self._pa_cmp_bs_rt = pa_phys_cmp_gm.shape[1]
        self._ws = ws_gm
        self._q = q_gm
        self._sinks = sinks_gm
        self._out = out_gm
        self._lse = softmax_lse
        self._ori_topk_length = ori_topk_length
        self._cmp_topk_length = cmp_topk_length

        self._cu_q = cu_seqlens_q

        self._pa_phys, self._pa_bt = pa_phys_gm, pa_bt_gm
        self._ori_idx = ori_idx_gm
        if const_expr(self.has_cmp):
            self._pa_phys_cmp, self._pa_bt_cmp = pa_phys_cmp_gm, pa_bt_cmp_gm
            self._cmp_idx = cmp_idx_gm
        # Address-prepass storage exists only in the vector-addressing template.
        _avec = self._addressing
        if const_expr(_avec != "off"):
            self._avec_bs_ori = pa_phys_gm.shape[1]
            self._avec_k1 = ori_idx_gm.shape[1]
            self._avec_k1_tab = _addr_tab_w(self._avec_k1)
            self._avec_k2_tab = 0
            if const_expr(self.has_cmp):
                self._avec_bs_cmp = pa_phys_cmp_gm.shape[1]
                self._avec_k2 = cmp_idx_gm.shape[1]
                self._avec_k2_tab = _addr_tab_w(self._avec_k2)
            if const_expr(_avec in ("local", "local32")):
                # Both page tables and four input rows take 86,080 B. This AIV owns a separate 10,240 B address output.
                self._addr_local_input = Buffer(MemLoc.UB, dtypes.int32, make_layout((1, _ADDR_LOCAL_INPUT_ELEMS)))
                self._addr_local_output = Buffer(MemLoc.UB, dtypes.int32, make_layout((1, _ADDR_LOCAL_OUTPUT_ELEMS)))
            if const_expr(self._addressing in ("pipe", "pipe32")):
                # DMA partitions are 32-byte aligned. Forty-eight elements cover index padding on both sides and
                # both length arrays.
                self._addr_pipe_bt1 = max(64, ((self._pa_bt.shape[1] + 7) // 8) * 8)
                self._addr_pipe_bt2 = 0
                pipe_k2 = 0
                if const_expr(self.has_cmp):
                    self._addr_pipe_bt2 = max(64, ((self._pa_bt_cmp.shape[1] + 7) // 8) * 8)
                    pipe_k2 = self._avec_k2
                self._addr_pipe_ori_index = self._addr_pipe_bt1 + self._addr_pipe_bt2
                self._addr_pipe_rows = min(
                    _ADDR_BATCH_ROWS,
                    (_ADDR_PIPE_INPUT_ELEMS - self._addr_pipe_ori_index - 48) // (_ADDR_PIPE_ORI_K + _ADDR_PIPE_CMP_K),
                )
                self._addr_pipe_cmp_index = (
                    self._addr_pipe_ori_index + ((self._addr_pipe_rows * self._avec_k1 + 7) // 8) * 8
                )
                self._addr_pipe_ori_length = self._addr_pipe_cmp_index + ((self._addr_pipe_rows * pipe_k2 + 7) // 8) * 8
                self._addr_pipe_cmp_length = self._addr_pipe_ori_length + 16
                self._addr_input_ring = RingBuffer(
                    MemLoc.UB,
                    dtypes.int32,
                    make_layout((1, _ADDR_PIPE_INPUT_ELEMS)),
                    depth=_ADDR_BATCH_DEPTH,
                )
                self._addr_out_ring = RingBuffer(
                    MemLoc.UB,
                    dtypes.int32,
                    make_layout((1, _ADDR_BATCH_ROWS * (_ADDR_PIPE_ORI_K + _ADDR_PIPE_CMP_K))),
                    depth=2,
                )
            tab_cols = self._avec_k1_tab + (self._avec_k2_tab if self.has_cmp else 0)
            self._addr_tab = addr_ws_gm.view(dtypes.int32).view(addr_ws_gm.shape[0] // 4 // tab_cols, tab_cols)
            if const_expr(_avec in ("local", "local32")):
                # The block index separates core-local copies of a query. Logical column order matches the pipelined
                # path.
                first_row = self.block_idx
                self._addr_tab = self._addr_tab[first_row : first_row + self._ori_idx.shape[0], 0:tab_cols]
            self._addr_bar_flag = MLA_ADDR_BAR
            # Both AIVs share an intra-sync ID; AIV1 uses the fixed ID offset on the AIC side.
            self._addr_bar_sid = 9

        # FA metadata follows the AscendC field layout.
        # A core owns rows [m_start,m_end], excluding m_end when s2_end is zero.
        # Boundary rows use the recorded S2 tile limits; zero denotes a full boundary.
        # Consecutive cores partition one contiguous (row,tile) interval.
        # Disabled cores have zero rows and only participate in required barriers.
        fa = self.block_idx * FA_METADATA_SIZE
        bn2_start = _i64(metadata_gm, fa + FA_BN2_START_INDEX)
        m_start_g = _i64(metadata_gm, fa + FA_M_START_INDEX)
        bn2_end = _i64(metadata_gm, fa + FA_BN2_END_INDEX)
        m_end_g = _i64(metadata_gm, fa + FA_M_END_INDEX)
        self._m_start = _i64(self._cu_q, 0, bn2_start) + m_start_g
        self._s2_start = _i64(metadata_gm, fa + FA_S2_START_INDEX)
        m_end = _i64(self._cu_q, 0, bn2_end) + m_end_g
        s2_end = _i64(metadata_gm, fa + FA_S2_END_INDEX)
        self._metadata_gm = metadata_gm
        self._first_fd = _i64(metadata_gm, fa + FA_FIRST_FD_DATA_WORKSPACE_IDX_INDEX)
        self._fd_async = _i64(metadata_gm, _FD_ASYNC_MODE_WORD)
        row_count = m_end - self._m_start + (1 if s2_end > 0 else 0)
        self._first_split_row = dtypes.int64(0) if self._s2_start > 0 else dtypes.int64(-1)
        self._last_split_row = row_count - 1 if s2_end > 0 else dtypes.int64(-1)
        # Zero s2 boundaries encode whole-row execution. Compute tile bounds
        # directly; the global FD gate is read only after the main loop.
        if const_expr(self._addressing != "off"):
            if const_expr(self._addressing in ("local", "local32")):
                if const_expr(self._is_compact):
                    self._addr_decode_group(row_count)
                else:
                    self._addr_precompute_local(row_count)
                    onchip_rewind(reset_sync_id=False)
            else:
                # Publish the address table before the main loop consumes it.
                if const_expr(self._addressing in ("pipe", "pipe32")):
                    self._addr_start_batch = bn2_start
                    self._addr_end_batch = bn2_end
                    # When reusing long queries, the AIC counts read-only query bounds while the AIV computes addresses.
                    # Decode retains the MTE1 issue order. A value of -1 leaves the count to the main loop.
                    active_queries = dtypes.int64(-1)
                    if is_aic() and self._ori_idx.shape[0] >= _KV_L2_PREFILL_MIN_QUERIES * self._b_rt:
                        active_queries = dtypes.int64(0)
                        for row in range(row_count):
                            row_begin, row_end = self.query_tile_range(row, row_count, s2_end)
                            active_queries += 1 if row_end > row_begin else 0
                    else:
                        self._addr_precompute_batched(row_count)
                    self._pipe_active_queries = active_queries
                # AIC waits for both AIV writes before releasing the block.
                # Use MTE1 so the wait does not block Q prefetch on MTE2.
                cube_sync_intra_wait(PIPE.MTE1, self._addr_bar_sid)
                cube_sync_intra_wait(PIPE.MTE1, self._addr_bar_sid + _AIV1_ID_OFFSET)
                # Wait and release must use the same pipe to preserve ordering.
                cube_sync_block_arrive(PIPE.MTE1, self._addr_bar_flag, mode=2)

                # The prepass MTE3 arrive follows the last workspace store;
                # its S wait observes both AIV completions through the AIC relay.
                # All address Buffer reads/writes are therefore complete before any
                # main-loop UB use. Rewind reclaims storage, not synchronization.
                onchip_rewind(reset_sync_id=False)

        if const_expr(wait_projection):
            if is_aiv():
                # Address setup uses only indices and page metadata. The Q/SWA
                # data published by projection is needed by the main pipeline.
                vec_sync_block_wait(PIPE.S, MLA_FRONT_ARRIVE, mode=0)
        self._setup_main_ub()

        if is_aic():
            self.pipeline_cube(row_count, s2_end)
        else:
            self.pipeline_vector(row_count, s2_end)

        # Empty queries never enter the delay line. Write their outputs after
        # draining so the shared output buffer cannot disturb pending PVs.
        for m_seq in range(0, row_count):
            m_idx = self._m_idx(m_seq)

            if self.subblock_idx == 0 and self._n_end_rt(m_idx) == 0:
                o_tile = tile_slice(self._out, (N1, self.tile_d), (m_idx, 0))
                self.vector.finalize_empty(o_tile, self._lse, m_idx)

        # The uniform fd_any field gates synchronization and reduction on every core.
        # Without split rows, skip both. Enabled AIVs reduce their assigned partials.
        if const_expr(self._is_decode):
            if _i64(metadata_gm, FD_USED_VEC_NUM_WORD) != 0:
                if is_aiv():
                    vec_sync_block_arrive(PIPE.MTE3, MLA_FD_REDUCE_FENCE, mode=0)
                    vec_sync_block_wait(PIPE.S, MLA_FD_REDUCE_FENCE, mode=0)
                cube_sync_all()
                vec_sync_all()
                onchip_rewind(reset_sync_id=False)
                self.vector._setup_fd_reduce_buffers()
                # A plan has at most seven FD records. Each one has two physical
                # half-rows. Assign eight workers to the first half, one per head.
                worker = self.block_idx * get_subblock_dim() + self.subblock_idx
                base = FD_METADATA_BASE + (worker // N1) * 2 * FD_METADATA_SIZE
                if _i64(metadata_gm, base + FD_CORE_ENABLE_INDEX) != 0:
                    slot = _i64(metadata_gm, base + FD_WORKSPACE_IDX_INDEX)
                    parts = _i64(metadata_gm, base + FD_WORKSPACE_NUM_INDEX)
                    row = _i64(metadata_gm, base + FD_M_IDX_INDEX)
                    fd_o, fd_ms = self._fd_workspace_views()
                    self.vector.decode_head(fd_o, fd_ms, self._out, row, worker % N1, parts, slot)
        else:
            fd_any = _i64(metadata_gm, FD_USED_VEC_NUM_WORD)
            if fd_any != 0:
                # Async FD drains local UB users here; per-slot ready polling below
                # provides remote publication ordering. Synchronous FD instead needs
                # the all-core barrier before reading any remote partials. Neither
                # RingBuffer rewind nor new local slots establish these cross-core dependencies.
                if self._fd_async == 1:
                    vec_sync_all()
                else:
                    global_sync_all()
                # After the barrier, reclaim main-loop UB for the full (8,512) FP32 reduction landing.
                onchip_rewind(reset_sync_id=False)
                self.vector._setup_fd_reduce_buffers()
                aiv_idx = self.block_idx * get_subblock_dim() + self.subblock_idx
                fd_metadata_base = FD_METADATA_BASE + aiv_idx * FD_METADATA_SIZE
                fd_enable = _i64(metadata_gm, fd_metadata_base + FD_CORE_ENABLE_INDEX)
                if fd_enable != 0:
                    fd_bn2 = _i64(metadata_gm, fd_metadata_base + FD_BN2_IDX_INDEX)
                    fd_m = _i64(metadata_gm, fd_metadata_base + FD_M_IDX_INDEX)
                    fd_row = _i64(self._cu_q, 0, fd_bn2) + fd_m
                    fd_ws = _i64(metadata_gm, fd_metadata_base + FD_WORKSPACE_IDX_INDEX)
                    fd_k = _i64(metadata_gm, fd_metadata_base + FD_WORKSPACE_NUM_INDEX)
                    fd_h0 = _i64(metadata_gm, fd_metadata_base + FD_M_START_INDEX)
                    fd_o, fd_ms = self._fd_workspace_views()
                    if self._fd_async == 1:
                        ready_word = _FD_READY_BASE + (fd_ws // 2) * 2 + self.subblock_idx
                        vec_busy_wait(metadata_gm[ready_word], dtypes.int32(1))
                        # Consume this launch's notification. The next launch may reuse
                        # metadata, so it must not observe the previous ready value.
                        vec_store_bypass(metadata_gm.ptr((ready_word,)), dtypes.int32(0))

                    # Dummy reducers must also consume and clear their ready words.
                    # Predication belongs after the barrier and async handshake.
                    if fd_h0 == 0 and self.subblock_idx == 0:
                        self.vector.fd_reduce(
                            fd_o,
                            fd_ms,
                            self.vector.fd_ub,
                            self._out,
                            self._lse,
                            fd_row,
                            fd_ws,
                            fd_k,
                            fd_h0,
                        )

    @staticmethod
    def _scale_idx(grp_lane, base: int, m16):
        # Scale gather uses uint16 indices, so its arithmetic requires a 16-bit mask.
        return rr.vadd(grp_lane, rr.vdups(base, dtypes.uint16), mask=m16)

    @jit
    def _setup_main_ub(self):
        # Allocate only after address-prepass storage is dead. L1/L0 and their
        # cross-core protocols remain live across rewind; do not reset IDs.
        self._ori_l2_hint, self._cmp_l2_hint = self.kv_l2_hints()
        tile_vec_m, tile_n = self.tile_vec_m, self.tile_n
        # Each 256-column channel holds an accumulator and a partial tile.
        self.result_channels = [
            RingBuffer(
                MemLoc.UB,
                dtypes.float32,
                make_layout((2 * tile_vec_m, 256)),
                depth=1,
                data_format="nd",
            )
            for half in range(2)
        ]
        self.qk_ub = RingBuffer(
            MemLoc.UB,
            dtypes.float32,
            make_layout((tile_vec_m, tile_n)),
            depth=1,
            data_format="nd",
        )
        self.p_out = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout(((tile_vec_m + 1) * tile_n,)))
        self.vector = Vector(
            tile_vec_m,
            tile_n,
            self.tile_d,
            self.subblock_idx,
            self._cache_cmp_l2,
        )

        if self.subblock_idx == 0:
            mem_copy(
                from_tensor(self.vector.sinks_ub, layout=make_layout((1, N1))),
                tile_slice(self._sinks, (1, N1), (0, 0)),
            )

        # Each AIV owns half the D columns for all eight query rows. Pad in UB
        # before publishing any Q face, including on a continuation core.
        self.q_nd = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((N1, _Q_HALF_D)))
        self.q_nz = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((_Q_FACE_COLS, _NZ_PAD_ROWS, _NZ_ROW)))

        # The existing scalar PA path accepts runtime page sizes and does not
        # allocate an on-chip buffer proportional to the block-table capacity.
        ch_rows = _TILE_ROWS
        # Gather leads dequantization by one tick. Fill two current lower slots before consuming the prior pair, up
        # to six in flight.
        self.ch_batch_bytes = RingBuffer(MemLoc.UB, dtypes.uint8, make_layout((2 * ch_rows, _COMBINE_DIM)), depth=3)
        # DMA and VF share one byte RingBuffer; interpret scale bits in registers.
        # Do not create a second typed RingBuffer for the same slot.
        self._v0_out = RingBuffer(
            MemLoc.UB,
            dtypes.bfloat16,
            make_layout((D // 16, _NZ_PAD_ROWS, 16)),
            depth=2,
        )

    # m_seq is the core-local query index; m_idx is the global query index.
    # n spans ORI then CMP tiles; tick increases continuously across queries.
    # Each pool uses its valid prefix for both gather and softmax masking.
    # CMP tile coordinates subtract the ORI tile count.
    # S2 start values are sparse-index column offsets, not token values.

    def _m_idx(self, m_seq: int):
        # Map the local query index with the preloaded metadata start.
        return self._m_start + m_seq

    @jit
    def _batch_of(self, m_idx: int):
        # Dynamic upper-bound search over the B query spans.
        lo, hi = 0, self._b_rt
        while lo < hi:
            mid = (lo + hi) // 2
            take = _i64(self._cu_q, 0, mid + 1) <= m_idx
            lo = mid + 1 if take else lo
            hi = hi if take else mid
        return lo

    @jit
    def _bound_after(self, batch: int, b_last: int):
        # Read the next batch boundary once. At the final span, return a sentinel
        # instead of reading beyond cu_q; this matches _batch_of clamping.
        nxt = batch + 1 if batch < b_last else b_last
        v = _i64(self._cu_q, 0, nxt)
        return v if batch < b_last else dtypes.int64(_ADDR_M_INF)

    def _cmp_tiles_rt(self, m_idx: int):
        w = self._csa_valid_w(m_idx)
        return (w + self.tile_n - 1) // self.tile_n

    @jit
    def _ori_valid_w(self, m_idx: int):
        # ORI width is min(K1, topk_length), or K1 when lengths are absent.
        # Promote it to runtime Int64 even without lengths so FD tile-bound
        # predicates remain SSA values rather than Python booleans.
        if const_expr(self._ori_topk_length is not None):
            return min(self._ori_idx.shape[1], _i64(self._ori_topk_length, m_idx))
        return dtypes.int64(self._ori_idx.shape[1])

    @jit
    def _cmp_topk_len(self, m_idx: int):
        if const_expr(self._cmp_topk_length is not None):
            return min(self._cmp_idx.shape[1], _i64(self._cmp_topk_length, m_idx))
        return dtypes.int64(self._cmp_idx.shape[1])

    def _ori_tiles_rt(self, m_idx: int):
        w = self._ori_valid_w(m_idx)
        return (w + self.tile_n - 1) // self.tile_n

    def _n_end_rt(self, m_idx: int):
        # Runtime query tile count: ORI tiles plus CMP tiles.
        ori_tiles = self._ori_tiles_rt(m_idx)
        if const_expr(not self.has_cmp):
            return ori_tiles
        return ori_tiles + self._cmp_tiles_rt(m_idx)

    @jit
    def _actual_n(self, m_idx: int, n):
        # Return the selected pool tile width for exponent and P masks.
        # The unselected conditional width does not describe an actual task.
        ori_w = self._ori_width(m_idx, n)
        if const_expr(not self.has_cmp):
            return ori_w
        ori_tiles = self._ori_tiles_rt(m_idx)
        cmp_tile_index = n - ori_tiles
        cmp_w = self._cmp_valid(m_idx, cmp_tile_index)
        return cmp_w if n >= ori_tiles else ori_w

    @jit
    def _ori_width(self, m_idx: int, n):
        w = self._ori_valid_w(m_idx)
        return min(self.tile_n, w - n * self.tile_n)

    def _csa_valid_w(self, m_idx: int):
        return self._cmp_topk_len(m_idx)

    @jit
    def _cmp_valid(self, m_idx: int, c):
        return min(self.tile_n, self._csa_valid_w(m_idx) - c * self.tile_n)

    @jit
    def _antiquant_vf_fp8_g32(self, kv_fp8, out):
        # ORI byte order is nope[448], rope[64], then 16 BF16 scales.
        # Dequantize four 128-value chunks through FP32 to BF16 and compact even lanes.
        # Each chunk uses four group-32 scales and writes matching NZ columns.
        subtile_rows = _TILE_ROWS
        scale_view = from_tensor(
            kv_fp8,
            layout=make_layout((_TILE_ROWS, _ROW_BF16)),
            dtype=dtypes.bfloat16,
            data_format="nd",
        )
        with vf(mode="simd"):
            m32, _ = rr.update_mask(_TILE_SIZE, elem_bits=32)
            m16, _ = rr.update_mask(_VL, elem_bits=16)
            m8, _ = rr.update_mask(256, elem_bits=8)
            row_bf16, row_fp8 = _ROW_BF16, _COMBINE_DIM

            # Load each token's inline scale once and reuse the registers for all four D chunks.
            for i in range(subtile_rows):
                scale_a = rr.vreinterpret_lanes(
                    rr.vload_broadcast(
                        scale_view,
                        _SCALE_BF16_OFF + i * row_bf16,
                        mode="elem2datablock",
                    ),
                    dtypes.bfloat16,
                )
                scale_b = rr.vreinterpret_lanes(
                    rr.vload_broadcast(
                        scale_view,
                        _SCALE_BF16_OFF + i * row_bf16 + 8,
                        mode="elem2datablock",
                    ),
                    dtypes.bfloat16,
                )
                s0, s1 = rr.vinterleave(scale_a, scale_a)
                s2, s3 = rr.vinterleave(scale_b, scale_b)
                scale_vectors = (s0, s1, s2, s3)
                for j in tuple(range(D // _KV_NUM_PER_LOOP)):
                    src_j = j * _KV_NUM_PER_LOOP
                    dst_j = src_j
                    s = i * row_fp8 + src_j
                    unpacked = rr.vload_unpack(kv_fp8, s, unpack_mode="b8_to_b16")
                    fp8 = rr.vreinterpret_lanes(unpacked, dtypes.float8_e4m3fn)
                    even = rr.vcast(fp8, dtypes.float32, mask=m8, reg_layout=rr.RegLayout.ZERO)
                    odd = rr.vcast(fp8, dtypes.float32, mask=m8, reg_layout=rr.RegLayout.TWO)
                    # Finite FP8 expands to FP32 with zero low 16 bits. Pack adjacent BF16 values.
                    even_bits = rr.vshr(rr.vreinterpret_lanes(even, dtypes.uint32), 16, mask=m32)
                    packed_bits = rr.vbitwise_or(even_bits, rr.vreinterpret_lanes(odd, dtypes.uint32), mask=m32)
                    raw = rr.vreinterpret_lanes(packed_bits, dtypes.bfloat16)
                    svec = scale_vectors[j]
                    packed = rr.vmul(raw, svec, mask=m16)
                    self._v0_store(out, i, dst_j, packed, m16)

    @jit
    def _antiquant_vf_fp4_g16(self, kv_fp8, out):
        # CMP layout: 224 nope bytes, 32 rope bytes, and 64 scale bytes.
        # UNPACK4 + packed FP4 reinterpret + quarter-0 cast.
        # Packed FP4 consumes an 8-bit mask; each byte expands to two BF16 values.
        # Scales follow groups of 16 features, and _v0_store writes NZ17 faces.
        subtile_rows = _TILE_ROWS
        scale_view = from_tensor(
            kv_fp8,
            layout=make_layout((_TILE_ROWS, _ROW_BF16)),
            dtype=dtypes.bfloat16,
            data_format="nd",
        )
        with vf(mode="simd"):
            m16, _ = rr.update_mask(_VL, elem_bits=16)
            row_fp8 = _COMBINE_DIM
            scale_off = SCALE_BF16_OFF_CMP

            # Gather each FP4 group scale from the byte buffer and interpret it as BF16.
            fm = rr.full_mask()
            fm.elem_bits = 8
            for i in range(subtile_rows):
                for p in tuple(range(D // _KV_NUM_PER_LOOP)):
                    src_p = p * _TILE_SIZE
                    dst_p = p * _KV_NUM_PER_LOOP
                    u = rr.vload_unpack(kv_fp8, src_p + i * row_fp8, unpack_mode=rr.UnpackMode.UNPACK4)
                    f4 = rr.vreinterpret_lanes(u, dtypes.fp4x2_e2m1)
                    vals = rr.vcast(f4, dtypes.bfloat16, mask=fm, reg_layout=rr.RegLayout.ZERO)
                    scales = rr.vreinterpret_lanes(
                        rr.vload_broadcast(
                            scale_view,
                            scale_off + i * _ROW_BF16 + 8 * p,
                            mode="elem2datablock",
                        ),
                        dtypes.bfloat16,
                    )
                    packed = rr.vmul(vals, scales, mask=m16)
                    self._v0_store(out, i, dst_p, packed, m16)

    def _v0_store(self, out, i, col, val, mask):
        # i is the token row and col the D column; offsets use BF16 elements.
        # NZ17 address = (col//16)*(17*16) + i*16 + col%16.
        # Each 16-column store advances by 17 blocks of 32 bytes; row 17 is padding.
        rr.vstore_strided(
            out,
            (col // 16) * _NZ_CHUNK + i * _NZ_ROW,
            val,
            mask,
            block_stride=_NZ_PAD_ROWS,
            repeat_stride=0,
        )

    @jit
    def kv_l2_hints(self):
        # Keep ORI cached; keep CMP cached on decode too when RSI_QSMLA_CMP_L2=1
        # because 6-20 consecutive V4.1 layers reuse the same 160 KB CMP KV source.
        ori_hint, cmp_hint = dtypes.int32(0), dtypes.int32(0)
        if const_expr(self.has_cmp and self._addressing != "off" and not self._cache_cmp_l2):
            query_count = self._q.shape[0] // N1
            cmp_hint = dtypes.int32(0) if query_count >= self._b_rt * _KV_L2_PREFILL_MIN_QUERIES else dtypes.int32(4)
        return ori_hint, cmp_hint

    @jit
    def gather_batch(
        self,
        raw_half,
        half,
        kv_pool,
        blk_table,
        blk_size,
        s2_start: int,
        n_real,
        idx_tab=None,
        idx_row=None,
        batch=None,
        is_cmp=False,
    ):
        # Each AIV handles four 16-token subblocks of a 128-token tile.
        # Pair DMA sorts KV and inline scales together; otherwise copy rows individually.
        # Tail rows use live addresses only; masked P excludes them from PV.
        # Both pools use 544-byte UB rows; cmp reads only its 320-byte payload.
        # Reuse launch-level hints for both paired and fallback row loads.
        kv_l2_policy = self._ori_l2_hint
        if const_expr(is_cmp):
            kv_l2_policy = self._cmp_l2_hint
        subtile_rows = _TILE_ROWS
        if const_expr(is_cmp):
            row_bytes = KV_ROW_BYTES_CMP
            page_stride = self._cmp_page_stride
        else:
            row_bytes = KV_ROW_BYTES_ORI
            page_stride = self._ori_page_stride
        n_rt = n_real
        # Cover physical storage including page gaps; do not flatten logical tokens.
        # mem_copy preserves the RingBuffer producer identity.
        storage_bytes = (kv_pool.shape[0] - 1) * page_stride + blk_size * row_bytes
        kv_bytes = kv_pool.view(storage_bytes)

        _mode = self._addressing
        _consumer_vec = _mode != "off"
        tab = None
        if const_expr(_mode != "off"):
            # Read the already-published PA row table directly in scalar gather.
            if const_expr(self._is_compact):
                tab = from_tensor(self._addr_local_output, layout=make_layout((8, 320)))
                # Rebase once for both chunks of this half-tile.
                idx_row = idx_row - self._m_start
            else:
                tab = self._addr_tab
            col_base = self._avec_k1_tab if const_expr(is_cmp) else 0
        # Every enqueued tile has n_real > 0. Write all subtiles, including
        # padding, so both AIVs publish one complete KV slot. QK masks padding;
        # PV uses zero probabilities there. Never publish an empty alias of KV.
        for chunk in range_constexpr(2):
            # Both AIVs publish each KV channel: 32 rows per AIV per half.
            # This keeps the retained QK/PV handoff counters consistent in the DSL.
            sub_b = half * 4 + self.subblock_idx * 2 + chunk
            sub_row = sub_b * subtile_rows
            buf = tile_slice(raw_half, (_TILE_ROWS, _COMBINE_DIM), (chunk, 0))
            bo_sp = 0 if batch is None else batch
            # Clamp padded rows to the final token in the valid prefix before addressing.
            last_off = n_rt - 1 - sub_row
            addresses = []
            pair_first = []
            pair_gap = []
            all_pairs_ok = dtypes.int32(1)
            if const_expr(self._is_compact):
                smallest = dtypes.int64(row_bytes)
            if const_expr(_consumer_vec):
                # Both preprocessing paths pad to a full 128-token tile, including valid addresses for tail columns.
                if const_expr(self._is_compact):
                    # Each AIV consumes its own two 32-row spans per tile.
                    index_base = (col_base + s2_start) // 2 + half * 32 + chunk * 16
                else:
                    index_base = col_base + s2_start + sub_row
                for pair in range_constexpr(subtile_rows // 2):
                    pair_row_offset = pair * 2
                    first_index_col = index_base + pair_row_offset
                    second_index_col = first_index_col + 1
                    first_row_index = _i64(tab, idx_row, first_index_col)
                    second_row_index = _i64(tab, idx_row, second_index_col)
                    if const_expr(self._addressing in ("local32", "pipe32")):
                        addr0 = first_row_index * 32
                        addr1 = second_row_index * 32
                    else:
                        addr0 = first_row_index * row_bytes
                        addr1 = second_row_index * row_bytes
                    first = min(addr0, addr1)
                    gap = max(addr0, addr1) - first
                    addresses.append(addr0)
                    addresses.append(addr1)
                    pair_first.append(first)
                    pair_gap.append(gap)
                    if const_expr(self._is_compact):
                        # At most 2**36 bytes between any decode32 addresses.
                        # Min reduction retains original order for duplicate tails.
                        smallest = min(smallest, gap)
                    else:
                        all_pairs_ok = (
                            (all_pairs_ok if gap - row_bytes <= _DMA_SOURCE_STRIDE_MAX_BYTES else dtypes.int32(0))
                            if gap >= row_bytes
                            else dtypes.int32(0)
                        )
                if const_expr(self._is_compact):
                    all_pairs_ok = dtypes.int32(1) if smallest >= row_bytes else dtypes.int32(0)
            else:
                for pair in range_constexpr(subtile_rows // 2):
                    pair_row_offset = pair * 2
                    pos0 = s2_start + sub_row + min(pair_row_offset, last_off)
                    pos1 = s2_start + sub_row + min(pair_row_offset + 1, last_off)
                    tok0 = _i64(idx_tab, idx_row, pos0)
                    tok1 = _i64(idx_tab, idx_row, pos1)
                    blk0, off0 = self.kvcache.pa_blk_off(blk_table, tok0, bo_sp, blk_size)
                    blk1, off1 = self.kvcache.pa_blk_off(blk_table, tok1, bo_sp, blk_size)
                    addr0 = blk0 * page_stride + off0 * row_bytes
                    addr1 = blk1 * page_stride + off1 * row_bytes
                    first = min(addr0, addr1)
                    gap = max(addr0, addr1) - first
                    addresses.append(addr0)
                    addresses.append(addr1)
                    pair_first.append(first)
                    pair_gap.append(gap)
                    all_pairs_ok = (
                        (all_pairs_ok if gap - row_bytes <= _DMA_SOURCE_STRIDE_MAX_BYTES else dtypes.int32(0))
                        if gap >= row_bytes
                        else dtypes.int32(0)
                    )
            # Deterministic level 3 requires sparse-index order, so disable pair sorting.
            all_pairs_ok = dtypes.int32(0) if self._batch_consistency != 0 else all_pairs_ok
            # Fill all 16 rows before publishing the slot. Reorder KV with inline scales;
            # QK/PV share that order. Duplicate tail addresses use per-row copies.
            if all_pairs_ok != 0:
                for pair in range_constexpr(subtile_rows // 2):
                    first = pair_first[pair]
                    second = first + pair_gap[pair]
                    dst = tile_slice(buf, (2, row_bytes), (pair, 0))
                    mem_copy(
                        dst,
                        (
                            kv_bytes[first : first + row_bytes,].view(1, row_bytes),
                            kv_bytes[second : second + row_bytes,].view(1, row_bytes),
                        ),
                        copy_options(l2_cache_ctl=kv_l2_policy),
                    )
            else:
                for pair_row_offset in range_constexpr(subtile_rows):
                    addr = addresses[pair_row_offset]
                    row = kv_bytes[addr : addr + row_bytes,].view(1, row_bytes)
                    mem_copy(
                        tile_slice(buf, (1, row_bytes), (pair_row_offset, 0)),
                        row,
                        copy_options(l2_cache_ctl=kv_l2_policy),
                    )

    @jit
    def antiquant_copy_batch(self, raw_half, half, kv_lower_rows_l1, kv_upper_rows_l1, is_cmp=False):
        # Consume the two 16-token slots from the prior gather. VF writes NZ17 and MTE3 publishes it into L1.
        subtile_rows = _TILE_ROWS
        for chunk in range_constexpr(2):
            v0_out = self._v0_out.next_write()
            rslot_bytes = tile_slice(raw_half, (_TILE_ROWS, _COMBINE_DIM), (chunk, 0))

            if const_expr(is_cmp):
                self._antiquant_vf_fp4_g16(rslot_bytes, v0_out)
            else:
                self._antiquant_vf_fp8_g32(rslot_bytes, v0_out)
            # NZ17 faces become one regular strided UB-to-L1 copy.
            src = from_tensor(
                v0_out,
                layout=make_layout((D // 16, subtile_rows * 16), stride=(_NZ_CHUNK, 1)),
            )
            lt = self.subblock_idx * 2 + chunk
            if half == 0:
                l1_nd = from_tensor(
                    kv_lower_rows_l1,
                    layout=make_layout((D // 16, self.tile_n // 2 * 16)),
                    data_format="nd",
                )
                dst = tile_slice(l1_nd, (D // 16, subtile_rows * 16), (0, lt))
                mem_copy(dst, src)
            else:
                l1_nd = from_tensor(
                    kv_upper_rows_l1,
                    layout=make_layout((D // 16, self.tile_n // 2 * 16)),
                    data_format="nd",
                )
                dst = tile_slice(l1_nd, (D // 16, subtile_rows * 16), (0, lt))
                mem_copy(dst, src)

    @jit
    def _addr_load_local_group(self, batch, first, nr):
        # Keep each query group within one batch. MTE2 fills both sets of indices, page tables, and lengths
        # consecutively.
        slot = self._addr_local_input
        bt = from_tensor(slot, layout=make_layout((1, _ADDR_COMPACT_BT)))
        _copy_addr_from_gm(bt, self._pa_bt, batch * self._pa_bt.shape[1], self._pa_bt.shape[1] * 4)
        sp = from_tensor(
            slot,
            layout=make_layout((1, _ADDR_LOCAL_ROWS * _ADDR_LOCAL_ORI_K)),
            offset=_ADDR_LOCAL_ORI_INDEX_OFFSET,
        )
        _copy_addr_from_gm(sp, self._ori_idx, first * self._avec_k1, nr * self._avec_k1 * 4)
        if const_expr(self._ori_topk_length is not None):
            lens = from_tensor(
                slot,
                layout=make_layout((1, 8 if const_expr(self._is_compact) else _ADDR_LOCAL_ROWS)),
                offset=_ADDR_LOCAL_ORI_LENGTH_OFFSET,
            )
            mem_copy(
                from_tensor(lens, layout=make_layout((1, nr))),
                self._ori_topk_length[first : first + nr,].view(1, nr),
            )
        if const_expr(self.has_cmp):
            bt = from_tensor(
                slot,
                layout=make_layout((1, _ADDR_COMPACT_BT)),
                offset=_ADDR_COMPACT_BT * 4,
            )
            _copy_addr_from_gm(
                bt,
                self._pa_bt_cmp,
                batch * self._pa_bt_cmp.shape[1],
                self._pa_bt_cmp.shape[1] * 4,
            )
            sp = from_tensor(
                slot,
                layout=make_layout((1, _ADDR_LOCAL_ROWS * _ADDR_LOCAL_CMP_K)),
                offset=_ADDR_LOCAL_CMP_INDEX_OFFSET,
            )
            _copy_addr_from_gm(sp, self._cmp_idx, first * self._avec_k2, nr * self._avec_k2 * 4)
            if const_expr(self._cmp_topk_length is not None):
                lens = from_tensor(
                    slot,
                    layout=make_layout((1, 8 if const_expr(self._is_compact) else _ADDR_LOCAL_ROWS)),
                    offset=_ADDR_LOCAL_CMP_LENGTH_OFFSET,
                )
                mem_copy(
                    from_tensor(lens, layout=make_layout((1, nr))),
                    self._cmp_topk_length[first : first + nr,].view(1, nr),
                )

    @jit
    def _addr_compute_local_side(
        self,
        sp,
        lens,
        bt,
        out,
        nr,
        kwidth,
        ktab,
        bs,
        tab_cols,
        col0,
        page_units,
        row_units,
    ):
        # Map INT32 indices to page IDs and then physical rows. Mask all gathers for empty rows.
        mask = rr.full_mask(elem_bits=32)
        # Merge the three fixed shifts using page-size masks, with no runtime branch in VF.
        page_size = rr.vdups(bs, dtypes.int32)
        row_mask = rr.vadds(page_size, -1, mask=mask)
        use64 = rr.veqs(page_size, 64, mask=mask)
        use256 = rr.veqs(page_size, 256, mask=mask)
        lane = rr.varange(0, dtypes.int32)
        # Each AIV generates 32 consecutive columns per half tile. MTE3 scatters the compact UB output to logical
        # columns.
        own_lane = rr.vadd(
            rr.vmuls(rr.vshr(lane, 5, mask=mask), 64, mask=mask),
            rr.vbitwise_and(lane, rr.vdups(dtypes.int32(31), dtypes.int32), mask=mask),
            mask=mask,
        )
        own_lane = rr.vadds(own_lane, dtypes.int32(self.subblock_idx) * 32, mask=mask)
        for row in cannbotdsl.range(dtypes.int32(0), dtypes.int32(nr), dtypes.int32(1), unroll=1):
            active = mask
            last = rr.vdups(dtypes.int32(kwidth - 1), dtypes.int32)
            if const_expr(lens is not None):
                width = rr.vload_broadcast(lens, row)
                width = rr.vmins(width, kwidth, mask=mask)
                active = rr.vgts(width, 0, mask=mask)
                last = rr.vadds(rr.vmaxs(width, 1, mask=mask), -1, mask=mask)
            for chunk in cannbotdsl.range(dtypes.int32(0), dtypes.int32(ktab // 128), dtypes.int32(1), unroll=1):
                mk = mask
                active_chunk = active
                pos = rr.vadds(own_lane, chunk * 128, mask=mk)
                col = rr.vmin(pos, last, mask=mk)
                if const_expr(self._has_pair_padding):
                    # Duplicate addresses force an entire 16-row DMA group to scalar copies.
                    # Only change groups with no live rows. Switching DMA on a partially
                    # masked group can sort its live pairs and change floating-point sums.
                    group = rr.vbitwise_and(pos, rr.vdups(dtypes.int32(-16), dtypes.int32), mask=mk)
                    dist = rr.vadd(group, rr.vmuls(last, -1, mask=mk), mask=mk)
                    short = rr.vbitwise_and(own_lane, rr.vdups(dtypes.int32(7), dtypes.int32), mask=mk)
                    pad = rr.vselect(own_lane, short, cond_mask=rr.vgts(last, 126, mask=mk))
                    col = rr.vselect(rr.vmin(pad, last, mask=mk), col, cond_mask=rr.vgts(dist, 0, mask=mk))
                source_col = rr.vadds(col, row * kwidth, mask=mk)
                idx = rr.vgather(sp, rr.vreinterpret(source_col, dtypes.uint32), mask=active_chunk)
                page = rr.vshr(idx, 7, mask=active_chunk)
                page = rr.vselect(rr.vshr(idx, 6, mask=active_chunk), page, cond_mask=use64)
                page = rr.vselect(rr.vshr(idx, 8, mask=active_chunk), page, cond_mask=use256)
                physical_page = rr.vgather(bt, rr.vreinterpret(page, dtypes.uint32), mask=active_chunk)
                # Compute the physical row as physical page ID times page size plus the within-page offset, exactly
                # in INT32.
                in_page = rr.vbitwise_and(idx, row_mask, mask=active_chunk)
                if const_expr(self._addressing == "local32"):
                    physical_base = rr.vmuls(physical_page, page_units, mask=active_chunk)
                    in_page_units = rr.vmuls(in_page, row_units, mask=active_chunk)
                    physical_row = rr.vadd(physical_base, in_page_units, mask=active_chunk)
                else:
                    physical_base = rr.vmuls(physical_page, bs, mask=active_chunk)
                    physical_row = rr.vadd(physical_base, in_page, mask=active_chunk)
                rr.vstore(out, row * tab_cols + col0 + chunk * 64, physical_row, mk)

    @jit
    def _addr_compute_local_group(self, slot, out, nr):
        bt1 = from_tensor(slot, layout=make_layout((1, _ADDR_COMPACT_BT)))
        sp1 = from_tensor(
            slot,
            layout=make_layout((1, _ADDR_LOCAL_ROWS * _ADDR_LOCAL_ORI_K)),
            offset=_ADDR_LOCAL_ORI_INDEX_OFFSET,
        )
        len1 = None
        if const_expr(self._ori_topk_length is not None):
            len1 = from_tensor(
                slot,
                layout=make_layout((1, 8 if const_expr(self._is_compact) else _ADDR_LOCAL_ROWS)),
                offset=_ADDR_LOCAL_ORI_LENGTH_OFFSET,
            )
        cols = (self._avec_k1_tab + (self._avec_k2_tab if self.has_cmp else 0)) // 2
        if const_expr(self.has_cmp):
            bt2 = from_tensor(
                slot,
                layout=make_layout((1, _ADDR_COMPACT_BT)),
                offset=_ADDR_COMPACT_BT * 4,
            )
            sp2 = from_tensor(
                slot,
                layout=make_layout((1, _ADDR_LOCAL_ROWS * _ADDR_LOCAL_CMP_K)),
                offset=_ADDR_LOCAL_CMP_INDEX_OFFSET,
            )
            len2 = None
            if const_expr(self._cmp_topk_length is not None):
                len2 = from_tensor(
                    slot,
                    layout=make_layout((1, 8 if const_expr(self._is_compact) else _ADDR_LOCAL_ROWS)),
                    offset=_ADDR_LOCAL_CMP_LENGTH_OFFSET,
                )
        nr = dtypes.int32(nr)
        cols = dtypes.int32(cols)
        kw1, kt1 = dtypes.int32(self._avec_k1), dtypes.int32(self._avec_k1_tab)
        if const_expr(self.has_cmp):
            kw2, kt2 = dtypes.int32(self._avec_k2), dtypes.int32(self._avec_k2_tab)
        ori_bs = dtypes.int32(self._avec_bs_ori)
        if const_expr(self.has_cmp):
            cmp_bs = dtypes.int32(self._avec_bs_cmp)
        with vf(mode="simd"):
            self._addr_compute_local_side(
                sp1,
                len1,
                bt1,
                out,
                nr,
                kw1,
                kt1,
                ori_bs,
                cols,
                dtypes.int32(0),
                dtypes.int32(self._ori_page_stride // 32),
                KV_ROW_BYTES_ORI // 32,
            )
            if const_expr(self.has_cmp):
                self._addr_compute_local_side(
                    sp2,
                    len2,
                    bt2,
                    out,
                    nr,
                    kw2,
                    kt2,
                    cmp_bs,
                    cols,
                    kt1 // 2,
                    dtypes.int32(self._cmp_page_stride // 32),
                    KV_ROW_BYTES_CMP // 32,
                )

    @jit
    def _addr_decode_group(self, nr):
        # One request. Even a seven-row partition fits the reserved
        # 1024/4096 index words, two padded length arrays and 2560 address words.
        if nr > 0:
            first = self._m_start
            self._addr_load_local_group(dtypes.int64(0), first, nr)
            self._addr_compute_local_group(self._addr_local_input, self._addr_local_output, nr)
        vec_sync_all()

    @jit
    def _addr_precompute_local(self, m_count):
        # The two AIVs write disjoint 32-column spans. Each main loop consumes only the columns produced by its own AIV.
        cols = self._avec_k1_tab + (self._avec_k2_tab if self.has_cmp else 0)
        batch = self._batch_of(self._m_start)
        bound = self._bound_after(batch, dtypes.int64(self._b_rt))
        current = dtypes.int64(0)
        while current < m_count:
            first = self._m_idx(current)
            while first >= bound:
                batch = batch + 1
                bound = self._bound_after(batch, dtypes.int64(self._b_rt))
            nr = min(_ADDR_LOCAL_ROWS, min(m_count - current, bound - first))
            self._addr_load_local_group(batch, first, nr)
            self._addr_compute_local_group(self._addr_local_input, self._addr_local_output, nr)
            # One strided MTE3 copy places each 32-column span in the full row, using the same numbering as the
            # pipelined path.
            bursts = nr * cols // 64
            flat = self._addr_tab.view(self._addr_tab.shape[0] * cols)
            first_col = first * cols
            dst = flat[first_col : first_col + nr * cols,].view(bursts, 64)
            dst = dst[0:bursts, self.subblock_idx * 32 : self.subblock_idx * 32 + 32]
            mem_copy(
                dst,
                from_tensor(self._addr_local_output, layout=make_layout((bursts, 32))),
            )
            current = current + nr
        # Each AIV consumes only its own address range. S waits for local MTE3 before reusing preprocessing storage.
        vec_sync_all()

    @jit
    def _addr_load_group(self, batch, first, nr):
        # The slot packs page tables, indices, and lengths at the current call's capacity. Groups stay within a batch.
        slot = self._addr_input_ring.next_write()
        bt = _addr_pipe_view(slot, 0, self._addr_pipe_bt1)
        _copy_addr_elements_from_gm(bt, self._pa_bt, batch * self._pa_bt.shape[1], self._pa_bt.shape[1])
        sp = _addr_pipe_view(slot, self._addr_pipe_ori_index, self._addr_pipe_rows * self._avec_k1)
        _copy_addr_elements_from_gm(sp, self._ori_idx, first * self._avec_k1, nr * self._avec_k1)
        if const_expr(self._ori_topk_length is not None):
            lens = _addr_pipe_view(slot, self._addr_pipe_ori_length, 16)
            mem_copy(
                from_tensor(lens, layout=make_layout((1, nr))),
                self._ori_topk_length[first : first + nr,].view(1, nr),
            )
        if const_expr(self.has_cmp):
            bt = _addr_pipe_view(slot, self._addr_pipe_bt1, self._addr_pipe_bt2)
            _copy_addr_elements_from_gm(
                bt,
                self._pa_bt_cmp,
                batch * self._pa_bt_cmp.shape[1],
                self._pa_bt_cmp.shape[1],
            )
            sp = _addr_pipe_view(slot, self._addr_pipe_cmp_index, self._addr_pipe_rows * self._avec_k2)
            _copy_addr_elements_from_gm(sp, self._cmp_idx, first * self._avec_k2, nr * self._avec_k2)
            if const_expr(self._cmp_topk_length is not None):
                lens = _addr_pipe_view(slot, self._addr_pipe_cmp_length, 16)
                mem_copy(
                    from_tensor(lens, layout=make_layout((1, nr))),
                    self._cmp_topk_length[first : first + nr,].view(1, nr),
                )

    @jit
    def _addr_compute_group_side(
        self,
        sp,
        lens,
        bt,
        out,
        nr,
        kwidth,
        chunks,
        bs,
        page_scale,
        tab_cols,
        col0,
        page_units,
        row_units,
    ):
        # Map INT32 indices to page IDs and then physical rows. Mask all gathers for empty rows.
        mask = rr.full_mask(elem_bits=32)
        # For page sizes 64, 128, and 256, compute the page ID as (idx * (256 / bs)) >> 8.
        page_size = rr.vdups(bs, dtypes.int32)
        row_mask = rr.vadds(page_size, -1, mask=mask)
        lane = rr.varange(0, dtypes.int32)
        for row in cannbotdsl.range(dtypes.int32(0), dtypes.int32(nr), dtypes.int32(1), unroll=1):
            active = mask
            last = rr.vdups(dtypes.int32(kwidth - 1), dtypes.int32)
            if const_expr(lens is not None):
                width = rr.vload_broadcast(lens, row)
                width = rr.vmins(width, kwidth, mask=mask)
                active = rr.vgts(width, 0, mask=mask)
                last = rr.vadds(rr.vmaxs(width, 1, mask=mask), -1, mask=mask)
            for chunk in cannbotdsl.range(dtypes.int32(0), chunks, dtypes.int32(1), unroll=1):
                mk = mask
                active_chunk = active
                col = rr.vmin(rr.vadds(lane, chunk * 64, mask=mk), last, mask=mk)
                source_col = rr.vadds(col, row * kwidth, mask=mk)
                idx = rr.vgather(sp, rr.vreinterpret(source_col, dtypes.uint32), mask=active_chunk)
                page = rr.vshr(rr.vmuls(idx, page_scale, mask=active_chunk), 8, mask=active_chunk)
                page_index = rr.vreinterpret(page, dtypes.uint32)
                # Look up the UB page table directly to avoid register prefix setup and two-way selection for each
                # group.
                physical_page = rr.vgather(bt, page_index, mask=active_chunk)
                # Compute the physical row as physical page ID times page size plus the within-page offset, exactly
                # in INT32.
                in_page = rr.vbitwise_and(idx, row_mask, mask=active_chunk)
                if const_expr(self._addressing == "pipe32"):
                    physical_base = rr.vmuls(physical_page, page_units, mask=active_chunk)
                    in_page_units = rr.vmuls(in_page, row_units, mask=active_chunk)
                    physical_row = rr.vadd(physical_base, in_page_units, mask=active_chunk)
                else:
                    physical_base = rr.vmuls(physical_page, bs, mask=active_chunk)
                    physical_row = rr.vadd(physical_base, in_page, mask=active_chunk)
                rr.vstore(out, row * tab_cols + col0 + chunk * 64, physical_row, mk)

    @jit
    def _addr_compute_group(self, slot, out, nr):
        bt1 = _addr_pipe_view(slot, 0, self._addr_pipe_bt1)
        sp1 = _addr_pipe_view(slot, self._addr_pipe_ori_index, self._addr_pipe_rows * self._avec_k1)
        len1 = None
        if const_expr(self._ori_topk_length is not None):
            len1 = _addr_pipe_view(slot, self._addr_pipe_ori_length, 16)
        cols = self._avec_k1_tab + (self._avec_k2_tab if self.has_cmp else 0)
        if const_expr(self.has_cmp):
            bt2 = _addr_pipe_view(slot, self._addr_pipe_bt1, self._addr_pipe_bt2)
            sp2 = _addr_pipe_view(slot, self._addr_pipe_cmp_index, self._addr_pipe_rows * self._avec_k2)
            len2 = None
            if const_expr(self._cmp_topk_length is not None):
                len2 = _addr_pipe_view(slot, self._addr_pipe_cmp_length, 16)
        nr = dtypes.int32(nr)
        cols = dtypes.int32(cols)
        kw1, kt1 = dtypes.int32(self._avec_k1), dtypes.int32(self._avec_k1_tab)
        if const_expr(self.has_cmp):
            kw2, _kt2 = dtypes.int32(self._avec_k2), dtypes.int32(self._avec_k2_tab)
        ori_bs = dtypes.int32(self._avec_bs_ori)
        ori_chunks = dtypes.int32(self._avec_k1_tab // 64)
        ori_page_scale = 4 if ori_bs == 64 else (2 if ori_bs == 128 else 1)
        if const_expr(self.has_cmp):
            cmp_bs = dtypes.int32(self._avec_bs_cmp)
            cmp_chunks = dtypes.int32(self._avec_k2_tab // 64)
            cmp_page_scale = 4 if cmp_bs == 64 else (2 if cmp_bs == 128 else 1)
        with vf(mode="simd"):
            self._addr_compute_group_side(
                sp1,
                len1,
                bt1,
                out,
                nr,
                kw1,
                ori_chunks,
                ori_bs,
                ori_page_scale,
                cols,
                dtypes.int32(0),
                dtypes.int32(self._ori_page_stride // 32),
                KV_ROW_BYTES_ORI // 32,
            )
            if const_expr(self.has_cmp):
                self._addr_compute_group_side(
                    sp2,
                    len2,
                    bt2,
                    out,
                    nr,
                    kw2,
                    cmp_chunks,
                    cmp_bs,
                    cmp_page_scale,
                    cols,
                    kt1,
                    dtypes.int32(self._cmp_page_stride // 32),
                    KV_ROW_BYTES_CMP // 32,
                )

    @jit
    def _addr_precompute_batched(self, m_count):
        cols = self._avec_k1_tab + (self._avec_k2_tab if self.has_cmp else 0)
        core = dtypes.int64(self.subblock_idx)
        per, tail = m_count // 2, m_count % 2
        start = per * core + min(core, tail)
        stop = start + per + (dtypes.int64(1) if core < tail else dtypes.int64(0))
        current = start
        # Metadata constrains each core's queries to a known batch interval. Staying in the same batch avoids a CU
        # lookup.
        batch, upper = self._addr_start_batch, self._addr_end_batch
        target = self._m_idx(start)
        while batch < upper:
            mid = (batch + upper) // 2
            take = _i64(self._cu_q, 0, mid + 1) <= target
            batch = mid + 1 if take else batch
            upper = upper if take else mid
        bound = self._bound_after(batch, dtypes.int64(self._b_rt))
        # Save the consumer's initial cursor before the input prefetch advances the batch cursor.
        read_batch, read_bound = batch, bound
        # Fill the input ring first. Then process the oldest group while refilling with later groups.
        for prefetch in range(_ADDR_BATCH_DEPTH - 1):
            if current < stop:
                first = self._m_idx(current)
                while first >= bound:
                    batch = batch + 1
                    bound = self._bound_after(batch, dtypes.int64(self._b_rt))
                nr = min(self._addr_pipe_rows, min(stop - current, bound - first))
                self._addr_load_group(batch, first, nr)
                current = current + nr
        consumed = start
        while consumed < stop:
            if current < stop:
                first = self._m_idx(current)
                while first >= bound:
                    batch = batch + 1
                    bound = self._bound_after(batch, dtypes.int64(self._b_rt))
                nr = min(self._addr_pipe_rows, min(stop - current, bound - first))
                self._addr_load_group(batch, first, nr)
                current = current + nr
            first = self._m_idx(consumed)
            while first >= read_bound:
                read_batch = read_batch + 1
                read_bound = self._bound_after(read_batch, dtypes.int64(self._b_rt))
            nr = min(self._addr_pipe_rows, min(stop - consumed, read_bound - first))
            slot = self._addr_input_ring.next_read()
            out = self._addr_out_ring.next_write()
            self._addr_compute_group(slot, out, nr)
            ready = self._addr_out_ring.next_read()
            mem_copy(
                self._addr_tab[first : first + nr, 0:cols],
                from_tensor(ready, layout=make_layout((nr, cols))),
            )
            consumed = consumed + nr
        vec_sync_intra_arrive(PIPE.MTE3, self._addr_bar_sid)
        vec_sync_block_wait(PIPE.S, self._addr_bar_flag, mode=2)

    @jit
    def gather_quantized(self, m_seq: int, n, half, actual_n, ori_tiles):
        # Choose the 32-token slot once outside the branch. Both input formats share the producer cursor.
        raw_half = self.ch_batch_bytes.next_write()
        m_idx = self._m_idx(m_seq)
        # Only scalar addressing needs a per-tile batch lookup.
        batch = None
        if const_expr(self._addressing == "off"):
            batch = self._batch_of(m_idx)

        if const_expr(not self.has_cmp):
            self.gather_batch(
                raw_half,
                half,
                self._pa_phys,
                self._pa_bt,
                self._pa_bs_rt,
                n * self.tile_n,
                actual_n,
                idx_tab=self._ori_idx,
                idx_row=m_idx,
                batch=batch,
                is_cmp=False,
            )
        else:
            ori_bound = ori_tiles
            if n >= ori_bound:
                cmp_tile_index = n - ori_bound
                self.gather_batch(
                    raw_half,
                    half,
                    self._pa_phys_cmp,
                    self._pa_bt_cmp,
                    self._pa_cmp_bs_rt,
                    cmp_tile_index * self.tile_n,
                    actual_n,
                    idx_tab=self._cmp_idx,
                    idx_row=m_idx,
                    batch=batch,
                    is_cmp=True,
                )
            else:
                self.gather_batch(
                    raw_half,
                    half,
                    self._pa_phys,
                    self._pa_bt,
                    self._pa_bs_rt,
                    n * self.tile_n,
                    actual_n,
                    idx_tab=self._ori_idx,
                    idx_row=m_idx,
                    batch=batch,
                    is_cmp=False,
                )

    @jit
    def stage_antiquant(self, n, ori_tiles, half, kv_lower_rows_l1, kv_upper_rows_l1):
        # Read the format from the delayed task. Pick the slot outside the branch and consume each half block once.
        raw_half = self.ch_batch_bytes.next_read()
        if const_expr(self.has_cmp):
            if n >= ori_tiles:
                self.antiquant_copy_batch(raw_half, half, kv_lower_rows_l1, kv_upper_rows_l1, True)
            else:
                self.antiquant_copy_batch(raw_half, half, kv_lower_rows_l1, kv_upper_rows_l1, False)
        else:
            self.antiquant_copy_batch(raw_half, half, kv_lower_rows_l1, kv_upper_rows_l1, False)

    @jit
    def stage_softmax(
        self,
        tick: int,
        m_seq: int,
        n,
        is_first: int,
        job: int,
        is_last: int,
        score,
        p_l1_write,
        actual_n,
    ):
        # The upper Q half is padding and never reads sink storage.
        continuation = self.subblock_idx != 0 or (m_seq == 0 and self._s2_start > 0)
        if actual_n == self.tile_n:
            if is_first == 1:
                if continuation:
                    self.vector.softmax_rest_full(
                        job,
                        tick,
                        self._scale,
                        True,
                        True,
                        score,
                        self.p_out,
                        actual_n,
                        False,
                    )
                else:
                    self.vector.softmax_rest_full(
                        job,
                        tick,
                        self._scale,
                        True,
                        True,
                        score,
                        self.p_out,
                        actual_n,
                        True,
                    )
            else:
                self.vector.softmax_rest_full(
                    job,
                    tick,
                    self._scale,
                    False,
                    True,
                    score,
                    self.p_out,
                    actual_n,
                    True,
                )
        else:
            if is_first == 1:
                if continuation:
                    self.vector.softmax_rest_full(
                        job,
                        tick,
                        self._scale,
                        True,
                        False,
                        score,
                        self.p_out,
                        actual_n,
                        False,
                    )
                else:
                    self.vector.softmax_rest_full(
                        job,
                        tick,
                        self._scale,
                        True,
                        False,
                        score,
                        self.p_out,
                        actual_n,
                        True,
                    )
            else:
                self.vector.softmax_rest_full(
                    job,
                    tick,
                    self._scale,
                    False,
                    False,
                    score,
                    self.p_out,
                    actual_n,
                    True,
                )
        source = self.p_out.view(self.tile_n // 16, (self.tile_vec_m + 1) * 16)[None, 0 : self.tile_vec_m * 16]
        target = tile_slice(
            from_tensor(
                p_l1_write,
                layout=make_layout((self.tile_n // 16, self.tile_cube_m * 16)),
                data_format="nd",
            ),
            (self.tile_n // 16, self.tile_vec_m * 16),
            (0, self.subblock_idx),
        )
        mem_copy(target, source)
        if is_last == 1:
            self.vector.finalize_softmax_state(job, self._scale)

    def next_kv(self, write):
        return (
            (
                self.matmul.kv_channels[0].next_write(),
                self.matmul.kv_channels[1].next_write(),
            )
            if write
            else (
                self.matmul.kv_channels[0].next_read(),
                self.matmul.kv_channels[1].next_read(),
            )
        )

    def next_result(self, write):
        lo = self.result_channels[0].next_write() if write else self.result_channels[0].next_read()
        hi = self.result_channels[1].next_write() if write else self.result_channels[1].next_read()
        return (
            tile_slice(lo, (self.tile_vec_m, 256), (0, 0)),
            tile_slice(lo, (self.tile_vec_m, 256), (1, 0)),
            tile_slice(hi, (self.tile_vec_m, 256), (0, 0)),
            tile_slice(hi, (self.tile_vec_m, 256), (1, 0)),
        )

    @jit
    def matmul_qk(self, kv_lower_rows_l1, kv_upper_rows_l1):
        self.matmul.bmm1_fanout_q(kv_lower_rows_l1, kv_upper_rows_l1)
        self.matmul.store_s(self.qk_ub.next_write())

    @jit
    def cube_pv(self, kv_lower_rows_l1, kv_upper_rows_l1, m_seq: int, n, is_first: int):
        self.matmul.compute_pv_fanout(
            self.p_l1.next_read(),
            self.next_result(True),
            kv_lower_rows_l1,
            kv_upper_rows_l1,
            is_first,
        )

    @jit
    def query_tile_range(self, m_seq, row_count, s2_end):
        tiles = self._n_end_rt(self._m_idx(m_seq))
        begin = self._s2_start if m_seq == 0 else dtypes.int64(0)
        end = (s2_end if s2_end > 0 else tiles) if m_seq == row_count - 1 else tiles
        return begin, end

    @jit
    def next_query(self, m_seq, row_count, s2_end):
        stop = row_count
        while m_seq < stop:
            begin, end = self.query_tile_range(m_seq, row_count, s2_end)
            stop = m_seq if end > begin else stop
            m_seq = m_seq if end > begin else m_seq + 1
        return m_seq

    @jit
    def stage_query(self, m_seq, first, kv_lower_rows_l1):
        # Load one [8,256] ND half per AIV, once per nonempty query/part.
        # Each 128-element VF store addresses eight successive 16-column
        # faces. Row 16 is bank padding, stripped by the UB -> L1 copy.
        if first == 1:
            q = tile_slice(self._q, (N1, _Q_HALF_D), (self._m_idx(m_seq), self.subblock_idx))
            mem_copy(self.q_nd, q, copy_options(l2_cache_ctl=4))
            with vf(mode="simd"):
                full = rr.full_mask(elem_bits=16)
                zero = rr.vdups(0.0, dtypes.bfloat16, mask=full)
                for row in range(N1):
                    for col in range_constexpr(_Q_HALF_D // _VL):
                        value = rr.vload(self.q_nd, row * _Q_HALF_D + col * _VL)
                        offset = col * _VL * _NZ_PAD_ROWS + row * _NZ_ROW
                        rr.vstore_strided(self.q_nz, offset, value, full, block_stride=_NZ_PAD_ROWS, repeat_stride=0)
                        rr.vstore_strided(
                            self.q_nz, offset + N1 * _NZ_ROW, zero, full, block_stride=_NZ_PAD_ROWS, repeat_stride=0
                        )
        # Carry the packed query with every KV slot. This reuses the KV
        # producer/consumer events and needs no new cross-core flags.
        source = from_tensor(
            self.q_nz, layout=make_layout((_Q_FACE_COLS, _NZ_ROW * TILE_CUBE_M), stride=(_NZ_CHUNK, 1))
        )
        target = from_tensor(
            kv_lower_rows_l1,
            layout=make_layout((D // _NZ_ROW, _NZ_ROW * TILE_CUBE_M)),
            offset=_KV_HALF_ELEMS * 2,
            data_format="nd",
        )
        mem_copy(tile_slice(target, (_Q_FACE_COLS, _NZ_ROW * TILE_CUBE_M), (self.subblock_idx, 0)), source)

    @jit
    def pipeline_cube(self, row_count, s2_end):
        m_seq = self.next_query(dtypes.int64(0), row_count, s2_end)
        if m_seq < row_count:
            begin, end = self.query_tile_range(m_seq, row_count, s2_end)
            kv_lower_rows_l1, kv_upper_rows_l1 = self.next_kv(False)
            self.matmul_qk(kv_lower_rows_l1, kv_upper_rows_l1)
            active_rows = dtypes.int64(0)
            if const_expr(self._addressing in ("pipe", "pipe32")):
                active_rows = self._pipe_active_queries
                if active_rows < 0:
                    active_rows = dtypes.int64(0)
                    for row in range(row_count):
                        row_begin, row_end = self.query_tile_range(row, row_count, s2_end)
                        active_rows += 1 if row_end > row_begin else 0
            else:
                for row in range(row_count):
                    row_begin, row_end = self.query_tile_range(row, row_count, s2_end)
                    active_rows += 1 if row_end > row_begin else 0
            for _ in range(active_rows):
                next_m = self.next_query(m_seq + 1, row_count, s2_end)
                for n in range(begin, end - 1):
                    previous_kv_lower_rows_l1, previous_kv_upper_rows_l1 = (
                        kv_lower_rows_l1,
                        kv_upper_rows_l1,
                    )
                    kv_lower_rows_l1, kv_upper_rows_l1 = self.next_kv(False)
                    self.matmul_qk(kv_lower_rows_l1, kv_upper_rows_l1)
                    self.cube_pv(
                        previous_kv_lower_rows_l1,
                        previous_kv_upper_rows_l1,
                        m_seq,
                        n,
                        1 if n == begin else 0,
                    )
                previous_kv_lower_rows_l1, previous_kv_upper_rows_l1 = (
                    kv_lower_rows_l1,
                    kv_upper_rows_l1,
                )
                if next_m < row_count:
                    kv_lower_rows_l1, kv_upper_rows_l1 = self.next_kv(False)
                    self.matmul_qk(kv_lower_rows_l1, kv_upper_rows_l1)
                self.cube_pv(
                    previous_kv_lower_rows_l1,
                    previous_kv_upper_rows_l1,
                    m_seq,
                    end - 1,
                    1 if end - begin == 1 else 0,
                )
                m_seq = next_m
                if m_seq < row_count:
                    begin, end = self.query_tile_range(m_seq, row_count, s2_end)

    @jit
    def run_vector_pipeline_step(self, delay, tick, draining, kv_lower_rows_l1, kv_upper_rows_l1):
        # Gather(t), dequantize(t-1), softmax(t-3), and update(t-4) retain independent lifetimes.
        score = self.qk_ub.next_read()
        p_l1_write = self.p_l1.next_write()
        results = self.next_result(False)
        gather = delay.tap(0)
        antiquant = delay.tap(1)
        # T6 keeps a full tick between KV publication and softmax.
        softmax = delay.tap(2 if const_expr(self._is_compact) else 3)
        update = delay.tap(3 if const_expr(self._is_compact) else 4)
        if not draining:
            self.gather_quantized(gather.m, gather.n, 0, gather.valid, gather.ori_tiles)
        if tick >= 1 and antiquant.n >= 0:
            self.stage_query(antiquant.m, antiquant.first, kv_lower_rows_l1)
            self.stage_antiquant(antiquant.n, antiquant.ori_tiles, 0, kv_lower_rows_l1, kv_upper_rows_l1)
        if tick >= (2 if const_expr(self._is_compact) else 3) and softmax.n >= 0:
            self.stage_softmax(
                softmax.t,
                softmax.m,
                softmax.n,
                softmax.first,
                softmax.sum_slot,
                softmax.last,
                score,
                p_l1_write,
                softmax.valid,
            )
        if not draining:
            self.gather_quantized(gather.m, gather.n, 1, gather.valid, gather.ori_tiles)
        if tick >= 1 and antiquant.n >= 0:
            self.stage_antiquant(antiquant.n, antiquant.ori_tiles, 1, kv_lower_rows_l1, kv_upper_rows_l1)
            kv_lower_rows_l1, kv_upper_rows_l1 = self.next_kv(True)
        if tick >= (3 if const_expr(self._is_compact) else 4) and update.n >= 0:
            self.vector.bind_result(results)
            if update.first == 1:
                for half in range_constexpr(2):
                    with vf(mode="simd"):
                        mask, _ = rr.update_mask(1, elem_bits=32)
                        value = rr.vload(results[half * 2], 0)
                        rr.vstore(results[half * 2], 0, value, mask)
            for half in range_constexpr(2):
                self.stage_update(update.t, update.m, update.last, update.first, update.sum_slot, half)
        delay.advance()
        return kv_lower_rows_l1, kv_upper_rows_l1

    @jit
    def pipeline_vector(self, row_count, s2_end):
        delay = SlotMajorDelayLineGroup()
        tick = dtypes.int64(0)
        job = dtypes.int64(0)
        kv_lower_rows_l1, kv_upper_rows_l1 = self.next_kv(True)
        for m_seq in range(row_count):
            begin, end = self.query_tile_range(m_seq, row_count, s2_end)
            m_idx = self._m_idx(m_seq)
            ori_length = self._ori_valid_w(m_idx)
            ori_tiles = (ori_length + self.tile_n - 1) // self.tile_n
            cmp_length = dtypes.int64(0)
            if const_expr(self.has_cmp):
                cmp_length = self._cmp_topk_len(m_idx)
            for n in range(begin, end):
                valid = min(self.tile_n, ori_length - n * self.tile_n)
                if const_expr(self.has_cmp):
                    if n >= ori_tiles:
                        valid = min(self.tile_n, cmp_length - (n - ori_tiles) * self.tile_n)
                delay.push(
                    m=m_seq,
                    n=n,
                    t=tick,
                    last=1 if n == end - 1 else 0,
                    first=1 if n == begin else 0,
                    sum_slot=job % 2,
                    valid=valid,
                    ori_tiles=ori_tiles,
                )
                kv_lower_rows_l1, kv_upper_rows_l1 = self.run_vector_pipeline_step(
                    delay, tick, False, kv_lower_rows_l1, kv_upper_rows_l1
                )
                tick = tick + 1
            job = job + (1 if end > begin else 0)
        for _ in range(3 if const_expr(self._is_compact) else 4):
            delay.push(m=0, n=-1, t=tick, last=0, first=0, sum_slot=0, valid=0, ori_tiles=0)
            kv_lower_rows_l1, kv_upper_rows_l1 = self.run_vector_pipeline_step(
                delay, tick, True, kv_lower_rows_l1, kv_upper_rows_l1
            )
            tick = tick + 1

    @jit
    def stage_update(self, tick: int, m_seq: int, is_last: int, is_first: int, sum_slot: int, half):
        # At a part boundary, normalize O and either stage the split part or write final output.
        # Empty rows bypass the pipeline and are finalized after draining.
        exp_idx = tick % 2
        sum_idx = sum_slot

        m_idx = self._m_idx(m_seq)
        if is_last == 1:
            split_count = dtypes.int64(1) if m_seq == self._first_split_row else dtypes.int64(0)
            split_count += dtypes.int64(1) if m_seq == self._last_split_row else dtypes.int64(0)
            if split_count > 0:
                if is_first == 1:
                    self.vector.update_o(half, True, True, exp_idx, sum_idx, False)
                else:
                    self.vector.update_o(half, False, True, exp_idx, sum_idx, False)
                if const_expr(half == 1):
                    # A leading continuation uses slot 0. A trailing split uses slot 1 only
                    # when this core also starts with a continuation.
                    part_idx = (
                        dtypes.int64(0) if m_seq == 0 else (dtypes.int64(1) if self._s2_start > 0 else dtypes.int64(0))
                    )
                    slot = self._first_fd + part_idx
                    if self.subblock_idx == 0:
                        fd_o, fd_ms = self._fd_workspace_views()
                        self.vector.stage_partial(fd_o, fd_ms, slot, sum_idx)
                    if self._fd_async == 1 and slot % 2 == 1:
                        # Both lanes publish, including the lane with no live heads.
                        # Drain MTE3 before publishing ready to the remote reducer.
                        # This is a local completion fence, not an all-core barrier.
                        vec_sync_all()
                        ready_word = _FD_READY_BASE + (slot // 2) * 2 + self.subblock_idx
                        vec_store_bypass(self._metadata_gm.ptr((ready_word,)), dtypes.int32(1))
            else:
                if is_first == 1:
                    self.vector.update_o(half, True, True, exp_idx, sum_idx, True)
                else:
                    self.vector.update_o(half, False, True, exp_idx, sum_idx, True)
                if self.subblock_idx == 0:
                    o_tile_gm = tile_slice(self._out, (N1, self.tile_d), (m_idx, 0))
                    self.vector.finalize_o(o_tile_gm, half, sum_idx, lse_gm=self._lse, lse_base=m_idx)
        else:
            if is_first == 1:
                pass
            else:
                self.vector.update_o(half, False, False, exp_idx, sum_idx, False)

    @jit
    def _fd_workspace_views(self):
        # FD views are needed only by split-row staging and final reduction.
        blocks = self._ws.shape[0] // WS_BYTES_PER_CORE
        slots = blocks * FD_SLOTS_PER_CORE
        fd_o0 = dtypes.int64(0)
        ws_f32 = self._ws.view(dtypes.float32)
        fd_o = ws_f32[fd_o0 : fd_o0 + slots * FD_O_ELEMS,].view(slots * TILE_CUBE_M, D)
        fd_ms0 = fd_o0 + slots * FD_O_ELEMS
        fd_ms = ws_f32[fd_ms0 : fd_ms0 + slots * FD_MS_ELEMS,].view(slots * FD_MS_ELEMS)
        return fd_o, fd_ms


def MqsmlaN8M16Kernel___call__(
    out_gm: Tensor,
    q_gm: Tensor,
    sinks_gm: Tensor,
    pa_phys_gm: Tensor,
    pa_bt_gm: Tensor,
    ws_gm: Tensor,
    pa_phys_cmp_gm: Tensor,
    pa_bt_cmp_gm: Tensor,
    cmp_idx_gm: Tensor,
    ori_idx_gm: Tensor,
    cu_seqlens_q: Tensor,
    softmax_lse: Tensor,
    ori_topk_length: Tensor,
    cmp_topk_length: Tensor,
    metadata_gm: Tensor,
    softmax_scale: dtypes.float32,
    batch_consistency: dtypes.int32,
    addr_ws_gm: Tensor,
    addr_mode: cannbotdsl.Constexpr[str] = "off",
    cache_cmp_l2: cannbotdsl.Constexpr[bool] = True,
):
    # Construct the pipeline inside the device trace, as the class launcher does.
    op = MqsmlaN8M16Kernel(TILE_CUBE_M, TILE_VEC_M, TILE_N, pa_phys_cmp_gm is not None, addr_mode, cache_cmp_l2)
    op(
        out_gm,
        q_gm,
        sinks_gm,
        pa_phys_gm,
        pa_bt_gm,
        ws_gm,
        pa_phys_cmp_gm,
        pa_bt_cmp_gm,
        cmp_idx_gm,
        ori_idx_gm,
        cu_seqlens_q,
        softmax_lse,
        ori_topk_length,
        cmp_topk_length,
        metadata_gm,
        softmax_scale,
        batch_consistency,
        addr_ws_gm,
    )


@cache
def _profiled_mqsmla_n8_m16_kernel(has_cmp, has_ori_length, has_cmp_length, has_lse):
    # Only present Tensor arguments can be reported. Scratch buffers are internal.
    inputs = (
        "q_gm",
        "sinks_gm",
        "pa_phys_gm",
        "pa_bt_gm",
        "ori_idx_gm",
        "cu_seqlens_q",
        "metadata_gm",
    )
    if has_cmp:
        inputs += ("pa_phys_cmp_gm", "pa_bt_cmp_gm", "cmp_idx_gm")
    if has_ori_length:
        inputs += ("ori_topk_length",)
    if has_cmp_length:
        inputs += ("cmp_topk_length",)
    outputs = ("out_gm", "softmax_lse") if has_lse else ("out_gm",)
    return kernel(
        MqsmlaN8M16Kernel___call__,
        profile=ProfileSpec(name="mqsmla_n8_m16", inputs=inputs, outputs=outputs),
    )


@host
def _run_mqsmla_n8_m16(
    q_gm: Tensor,
    ori_kv_gm: Tensor,
    ori_idx_gm: Tensor,
    ori_bt_gm: Tensor,
    ori_len_gm: Tensor,
    out_gm: Tensor,
    sinks_gm: Tensor,
    cu_seqlens_q: Tensor,
    metadata_gm: Tensor,
    workspace_gm: Tensor,
    cmp_kv_gm: Tensor = None,
    cmp_idx_gm: Tensor = None,
    cmp_bt_gm: Tensor = None,
    cmp_len_gm: Tensor = None,
    lse_gm: Tensor = None,
    softmax_scale: dtypes.float32 = 1.0,
    batch_consistency: dtypes.int32 = 0,
    addr_ws_gm: Tensor = None,
    addr_mode: cannbotdsl.Constexpr[str] = "off",
    cache_cmp_l2: cannbotdsl.Constexpr[bool] = True,
):
    """Adapt dynamic tensor views and launch the device kernel from a JIT entry."""
    # Adapt DSL views during tracing without torch data conversions.
    # Flatten Q/O to [T1*8,512], indices to [T1,K], lengths to [T1],
    # cu_q to [1,B+1], sinks to [1,8], and LSE to [T1*8].
    # Keep KV byte-addressed so physical page padding cannot become logical tokens.
    m_rows = q_gm.shape[0] * q_gm.shape[1]
    q_flat = q_gm.view(m_rows, D)
    out_flat = out_gm.view(m_rows, D)
    ori_pool = ori_kv_gm
    ori_idx_flat = ori_idx_gm.view(ori_idx_gm.shape[0] * ori_idx_gm.shape[1], ori_idx_gm.shape[2])
    ori_len_flat = None
    if const_expr(ori_len_gm is not None):
        ori_len_flat = ori_len_gm.view(ori_len_gm.shape[0] * ori_len_gm.shape[1])
    cu_q = cu_seqlens_q.view(1, cu_seqlens_q.shape[0])
    sinks_k = sinks_gm.view(1, q_gm.shape[1])
    lse_flat = None
    if const_expr(lse_gm is not None):
        lse_flat = lse_gm.view(lse_gm.shape[1] * lse_gm.shape[2])
    cmp_pool = None
    cmp_idx_flat = None
    cmp_len_flat = None
    if const_expr(cmp_kv_gm is not None):
        cmp_pool = cmp_kv_gm
        cmp_idx_flat = cmp_idx_gm.view(cmp_idx_gm.shape[0] * cmp_idx_gm.shape[1], cmp_idx_gm.shape[2])
        if const_expr(cmp_len_gm is not None):
            cmp_len_flat = cmp_len_gm.view(cmp_len_gm.shape[0] * cmp_len_gm.shape[1])
    op = _profiled_mqsmla_n8_m16_kernel(
        cmp_kv_gm is not None,
        ori_len_gm is not None,
        cmp_len_gm is not None,
        lse_gm is not None,
    )
    # Each core has two FD staging slots; workspace capacity determines the dynamic launch grid.
    blocks = workspace_gm.shape[0] // WS_BYTES_PER_CORE
    op[blocks](
        out_flat,
        q_flat,
        sinks_k,
        ori_pool,
        ori_bt_gm,
        workspace_gm,
        cmp_pool,
        cmp_bt_gm,
        cmp_idx_flat,
        ori_idx_flat,
        cu_q,
        lse_flat,
        ori_len_flat,
        cmp_len_flat,
        metadata_gm,
        softmax_scale,
        batch_consistency,
        addr_ws_gm,
        addr_mode,
        cache_cmp_l2,
    )


def clear_caches():
    """Close cached executables."""
    with _COMPILED_KERNEL_LOCK:
        for compiled in _COMPILED_KERNELS.values():
            compiled.close()
        _COMPILED_KERNELS.clear()


def _select_addr_mode(ori_kv, ori_bt, ori_idx, cmp_kv, cmp_bt, cmp_idx):
    """Select staging and address units; K/page widths remain dynamic in AOT."""
    dense = _addr_vec_eligible(ori_kv, ori_bt, ori_idx, cmp_kv, cmp_bt, cmp_idx)

    def supports_units32(kv, row_bytes):
        bs, stride = kv.shape[1], kv.stride(0)
        # Keep signed int32 units; widening happens before conversion to bytes.
        return (
            bs in (64, 128, 256)
            and stride >= bs * row_bytes
            and stride % 32 == 0
            and row_bytes % 32 == 0
            and ((kv.shape[0] - 1) * stride + (bs - 1) * row_bytes) // 32 < 2**31
        )

    if not dense and not (
        supports_units32(ori_kv, KV_ROW_BYTES_ORI) and (cmp_kv is None or supports_units32(cmp_kv, KV_ROW_BYTES_CMP))
    ):
        return "off"
    has_cmp = cmp_kv is not None
    local_fits = (
        ori_bt.shape[1] <= _ADDR_COMPACT_BT
        and ori_idx.shape[2] <= _ADDR_LOCAL_ORI_K
        and (not has_cmp or cmp_bt.shape[1] <= _ADDR_COMPACT_BT)
        and (not has_cmp or cmp_idx.shape[2] <= _ADDR_LOCAL_CMP_K)
    )
    pipe_fits = (
        ori_bt.shape[1] <= _ADDR_PIPE_BT
        and ori_idx.shape[2] <= _ADDR_PIPE_ORI_K
        and (not has_cmp or cmp_bt.shape[1] <= _ADDR_PIPE_BT)
        and (not has_cmp or cmp_idx.shape[2] <= _ADDR_PIPE_CMP_K)
    )
    if not dense:
        if local_fits and ori_idx.shape[0] <= _ADDR_LOCAL_MAX_ROWS:
            return "local32"
        if pipe_fits:
            return "pipe32"
        return "local32" if local_fits else "off"
    if local_fits and ori_idx.shape[0] <= _ADDR_LOCAL_MAX_ROWS:
        return "local"
    if pipe_fits:
        return "pipe"
    return "local" if local_fits else "off"


def _get_compiled_variant(
    has_cmp,
    has_ori_length,
    has_cmp_length,
    has_lse,
    addr_mode,
):
    """Cache the immutable specialization; publish only after compilation succeeds."""
    if addr_mode not in (*_ADDR_VEC_MODES, "decode", "decode32", "compact32", "swa32"):
        raise ValueError(f"Unsupported address mode: {addr_mode}")
    variant = (has_cmp, has_ori_length, has_cmp_length, has_lse, addr_mode)
    with _COMPILED_KERNEL_LOCK:
        if variant not in _COMPILED_KERNELS:
            _COMPILED_KERNELS[variant] = cannbotdsl.compile(
                _run_mqsmla_n8_m16,
                *mla_tensor_specs(*variant),
                addr_mode=addr_mode,
                cache_cmp_l2=True,
            )
        return _COMPILED_KERNELS[variant]


def mla_tensor_specs(
    has_cmp,
    has_ori_length,
    has_cmp_length,
    has_lse,
    addr_mode,
):
    """Declare the dynamic signature; the caller holds the compilation lock."""
    rows = Dim("T1", min=1)
    batch = Dim("B", min=1)
    ori_block_size = Dim("ORI_BS", min=1, max=_MAX_PA_BLOCK_SIZE)
    cmp_block_size = Dim("CMP_BS", min=1, max=_MAX_PA_BLOCK_SIZE)
    ori_table_width = Dim("ORI_BT", min=1)
    cmp_table_width = Dim("CMP_BT", min=1)
    ori_slots = Dim("K1", min=1)
    cmp_slots = Dim("K2", min=1)
    ori_stride = Dim("ORI_STRIDE", min=1)
    cmp_stride = Dim("CMP_STRIDE", min=1)
    # Divisibility lets the kernel recover its runtime launch grid.
    workspace_bytes = Dim("WORKSPACE_BYTES", min=WS_BYTES_PER_CORE, multiple_of=WS_BYTES_PER_CORE)
    i32 = dtypes.int32
    # Argument order matches _run_mqsmla_n8_m16, including absent optional tensors.
    specs = (
        TensorSpec((rows, N1, D), dtypes.bfloat16),
        TensorSpec(
            (Dim("ORI_PAGES", min=1), ori_block_size, N2, KV_ROW_BYTES_ORI),
            dtypes.uint8,
            stride=(ori_stride, KV_ROW_BYTES_ORI, KV_ROW_BYTES_ORI, 1),
        ),
        TensorSpec((rows, N2, ori_slots), i32),
        TensorSpec((batch, ori_table_width), i32),
        TensorSpec((rows, N2), i32) if has_ori_length else None,
        TensorSpec((rows, N1, D), dtypes.bfloat16),
        TensorSpec((N1,), dtypes.float32),
        TensorSpec((batch + 1,), i32),
        TensorSpec((MQSMLA_METADATA_TOTAL_SIZE,), i32),
        TensorSpec((workspace_bytes,), dtypes.uint8),
        TensorSpec(
            (Dim("CMP_PAGES", min=1), cmp_block_size, N2, KV_ROW_BYTES_CMP),
            dtypes.uint8,
            stride=(cmp_stride, KV_ROW_BYTES_CMP, KV_ROW_BYTES_CMP, 1),
        )
        if has_cmp
        else None,
        TensorSpec((rows, N2, cmp_slots), i32) if has_cmp else None,
        TensorSpec((batch, cmp_table_width), i32) if has_cmp else None,
        TensorSpec((rows, N2), i32) if has_cmp_length else None,
        TensorSpec((N2, rows, N1), dtypes.float32) if has_lse else None,
        dtypes.float32,
        i32,
        TensorSpec((Dim("ADDR_WS_BYTES", min=1),), dtypes.uint8) if addr_mode != "off" else None,
    )
    return specs


def build_mla_decode_stage(
    has_cmp: bool,
    addr_mode: str,
    score_ring_depth: int = 4,
    wait_front_event: bool = False,
):
    """Return the native MLA/SWA body for a retained-address fusion stage."""
    if addr_mode not in ("compact32", "swa32") or has_cmp != (addr_mode == "compact32"):
        raise ValueError("Select compact32 for compressed MLA or swa32 for SWA")
    if score_ring_depth != 4:
        raise ValueError("The fused MLA pipeline has four stages")

    @jit
    def decode(
        out: Tensor,
        query: Tensor,
        sinks: Tensor,
        ori: Tensor,
        ori_table: Tensor,
        workspace: Tensor,
        cmp: Tensor,
        cmp_table: Tensor,
        cmp_indices: Tensor,
        ori_indices: Tensor,
        cu: Tensor,
        ori_lengths: Tensor,
        cmp_lengths: Tensor,
        metadata: Tensor,
        scale: dtypes.float32,
        batch_consistency: dtypes.int32,
        address: Tensor,
    ):
        pipeline = MqsmlaN8M16Kernel(TILE_CUBE_M, TILE_VEC_M, TILE_N, has_cmp, addr_mode)
        pipeline(
            out,
            query,
            sinks,
            ori,
            ori_table,
            workspace,
            cmp,
            cmp_table,
            cmp_indices,
            ori_indices,
            cu,
            None,
            ori_lengths,
            cmp_lengths,
            metadata,
            scale,
            batch_consistency,
            address,
            wait_front_event,
        )

    return decode
