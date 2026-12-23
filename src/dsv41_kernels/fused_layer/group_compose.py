# SPDX-License-Identifier: Apache-2.0
"""Track F: Multi-layer persistent TP8 decode superkernel with cross-layer QKV_a L1 prefetch.

Executes a consecutive chain of N fused TP8 decoder layers inside a single NPU
kernel launch using a compact GM int64 pointer descriptor table. Peels layer 0
cleanly before ``for layer in dsl.range(1, n_layers):`` so every stage keeps
exact straight-line on-chip rewind epochs matching single-layer ``compose.py``.
During W4B each active owner prefetches the requested number of QKV chunks
for the next layer. Additional stripes on a 28/56 stream refill the same L1
space after its first consumer has retired.
"""

from dataclasses import dataclass
from functools import cache

from .._internal.ascendc import program
from .._internal.core_grid import TRACK_F_GRID, TRACK_OWNERS, CoreGrid, stream_grid
from .._internal.sync_contract import GROUP_NEXT_QKV, MLA_FRONT_ARRIVE, W4B_P8_SYNC
from .spec import BackEndKind, FrontEndKind, FusedLayerSpec

# Per-layer GM int64 descriptor table columns (34 pointers per layer = 272 B/layer).
DESC_WQKV = 0
DESC_WQKV_SF = 1
DESC_Q_GAMMA = 2
DESC_KV_GAMMA = 3
DESC_WQB = 4
DESC_WQB_SF = 5
DESC_ORI = 6
DESC_SINKS = 7
DESC_WA = 8
DESC_SA = 9
DESC_WB = 10
DESC_SB = 11
DESC_FN = 12
DESC_SC = 13
DESC_BS = 14
DESC_GAMMA = 15
DESC_N1_GW = 16
DESC_N1_TEXT = 17
DESC_N1_VISUAL = 18
DESC_N1_A = 19
DESC_N1_SA = 20
DESC_W13 = 21
DESC_S13 = 22
DESC_W2 = 23
DESC_S2 = 24
DESC_Z = 25
DESC_SZ = 26
DESC_FN2 = 27
DESC_SC2 = 28
DESC_BS2 = 29
DESC_GAMMA2 = 30
DESC_ORI_STRIDE = 31
DESC_ORI_TABLE = 32
DESC_P_SLOTS = 33
DESC_COLS = 34


@dataclass(frozen=True, slots=True)
class FusedGroupSpec:
    """Compile-time specialization for a multi-layer fused decode group."""

    layer_spec: FusedLayerSpec
    head_mla_only: bool = True
    qkv_preload_chunks: int = 4
    tail_boundary_moe: bool = False

    def __post_init__(self) -> None:
        s = self.layer_spec
        if self.qkv_preload_chunks not in (4, 5):
            raise ValueError(f"Unsupported qkv_preload_chunks={self.qkv_preload_chunks}")
        valid_target = s.num_tokens == 6 and not s.swa_only and s.projection_stride == 6 and s.w4b_gsf_stride == 6
        valid_draft = (
            s.num_tokens == 5
            and s.swa_only
            and not self.head_mla_only
            and s.projection_stride in (5, 32)
            and s.w4b_gsf_stride == s.projection_stride
        )
        if (
            not (valid_target or valid_draft)
            or s.front_end is not FrontEndKind.R21_MLA
            or s.back_end is not BackEndKind.W4A_N1_FULL
            or s.w4b_mhc_mode != 2
        ):
            raise ValueError(f"Unsupported FusedGroupSpec base layer_spec: {s}")


@cache
def track_f_variants() -> dict[FusedGroupSpec, str]:
    target = FusedLayerSpec(6, FrontEndKind.R21_MLA, BackEndKind.W4A_N1_FULL, swa_only=False)
    draft = FusedLayerSpec(
        5,
        FrontEndKind.R21_MLA,
        BackEndKind.W4A_N1_FULL,
        swa_only=True,
        quant_mode=0,
        projection_stride=32,
        w4b_gsf_stride=32,
    )
    return {
        FusedGroupSpec(target): "track_f_head",
        FusedGroupSpec(target, tail_boundary_moe=True): "track_f_tail",
        FusedGroupSpec(draft, head_mla_only=False, tail_boundary_moe=True): "track_f_draft",
    }


def compile_fused_decode_group(group_spec: FusedGroupSpec, grid: CoreGrid | None = None):
    """Dispatch only exact, fully matched specializations to the standalone library."""
    import torch

    grid = stream_grid(torch.npu.current_stream(), grid)
    name = track_f_variants().get(group_spec)
    if name is not None:
        fn = program(name, grid)
        if fn is not None:
            return fn
    return _compile_group_dsl(group_spec, grid)


@cache
def _compile_group_dsl(group_spec: FusedGroupSpec, grid: CoreGrid = TRACK_F_GRID):
    """Compile one persistent multi-layer device kernel for arbitrary N >= 1 layers."""
    import cannbotdsl as dsl
    from cannbotdsl import (
        PIPE,
        Buffer,
        Dim,
        MemLoc,
        Tensor,
        TensorSpec,
        copy_options,
        get_block_idx,
        host,
        is_aic,
        is_aiv,
        kernel,
        mem_copy,
    )
    from cannbotdsl import dtypes as dt
    from cannbotdsl.lang.constexpr import range_constexpr
    from cannbotdsl.ops.cube import enable_fp8, set_fp32_mode, set_mmad_direction
    from cannbotdsl.ops.sync import (
        BlockSync,
        cube_pipe_barrier,
        global_sync_all,
        onchip_rewind,
        vec_pipe_barrier,
        vec_sync_block_arrive,
    )
    from cannbotdsl.tensor import from_tensor, make_layout, make_pointer, make_tensor, tile_slice

    from ..attention.qsmla_n8_dsl import build_mla_decode_stage, mla_tensor_specs
    from ..attention.r21_projection import (
        H_DIM,
        Q_A_WIDTH,
        Q_OUT_WIDTH,
        QKV_WIDTH,
        SWA_KV_WIDTH,
        build_r21_projection_stage,
        r21_projection_tensor_specs,
    )
    from ..moe.fp4_moe import (
        DN_BIG,
        DN_TILE_BYTES,
        DSPARK_EXPERTS,
        KP,
        N_UP,
        TARGET_EXPERTS,
        build_fp4_moe_stage,
    )
    from .compose import _w4b_tensor_specs
    from .w4a import build_w4a_stage, w4a_tensor_specs
    from .w4b import build_w4b_stage

    resident_aic = grid.num_aic
    spec = group_spec.layer_spec
    head_mla_only = group_spec.head_mla_only
    preload_chunks = group_spec.qkv_preload_chunks
    tail_boundary_moe = group_spec.tail_boundary_moe
    rows = spec.num_tokens
    has_cmp = not spec.swa_only
    ori_width = 256 if rows == 5 else 128
    addr_mode = "compact32" if has_cmp else "swa32"
    experts = DSPARK_EXPERTS if rows == 5 else TARGET_EXPERTS

    proj_pre = build_r21_projection_stage(
        rows, spec.projection_stride, has_cmp, preloaded_qkv_chunks=preload_chunks, grid=grid
    )
    mla_body = build_mla_decode_stage(has_cmp, addr_mode, wait_front_event=True)
    w4a = build_w4a_stage(spec, after_mla=True, grid=grid)
    fp4 = build_fp4_moe_stage(spec, grid=grid)
    w4b = build_w4b_stage(spec, grid=grid)
    w4b_tail = build_w4b_stage(spec, boundary_moe=True, grid=grid) if tail_boundary_moe else None

    w4a_specs = w4a_tensor_specs(spec)
    w4b_specs = _w4b_tensor_specs(spec)
    orig_mla = mla_tensor_specs(has_cmp, True, has_cmp, False, addr_mode)
    mla_specs = tuple(ts for i, ts in enumerate(orig_mla) if i not in (5, 14))
    proj_specs = r21_projection_tensor_specs(rows, spec.projection_stride)

    desc_spec = TensorSpec((Dim("NL", min=1), DESC_COLS), dt.int64)

    @dsl.jit
    def _ptr_view(addr, shape, dtype):
        return make_tensor(make_pointer(dtype, addr, MemLoc.GM), make_layout(shape))

    @dsl.jit
    def _gm_1d(addr, n: dsl.Constexpr[int], dtype: dsl.Constexpr):
        return make_tensor(make_pointer(dtype, addr, MemLoc.GM), make_layout((n,)))

    @dsl.jit
    def _run_one_layer(
        layer,
        is_head_no_r21: dsl.Constexpr[bool],
        use_preloaded_qkv: dsl.Constexpr[bool],
        has_next_layer: dsl.Constexpr[bool],
        core,
        s_next_qkv,
        o_gm, cos_gm, sin_gm, xf, xs, mid, mf, ms, win, rank,
        pre, post, comb, mhc_scr, nres, npre, npost, ncomb,
        ybf, yfp8, ysf, neps, heps, n1_img, n1_mult, n1_logits, n1_ids,
        n1_prob, n1_meta, n1_xfp4, n1_sxfp4, n1_gu_s, gu4, q4, sf4,
        part24, q_s, sf_s, shared, moe_out, next_y, px, px_sf, neps2, heps2,
        ori_proto, ori_idx, ori_table, ori_lengths, cu, metadata, workspace,
        cmp, cmp_idx, cmp_table, cmp_lengths, attn_scale, attn_batch, address,
        p_cos, p_sin, p_slots, p_cache_proto, p_combined, p_scale_staging,
        p_q_quant, p_q_scale, p_q_norm, p_query, p_gap, p_q_eps, p_kv_eps,
        desc_gm, n_layers,
        head_res_in_ptr, res_ping_ptr, res_pong_ptr, out_res_ptr, head_query_ptr, p_query_ptr,
    ):
        ori_addr = dt.int64(desc_gm[layer, DESC_ORI])
        ori_stride_l = dt.int64(desc_gm[layer, DESC_ORI_STRIDE])
        ori_table_l = make_tensor(
            make_pointer(dt.int32, dt.int64(desc_gm[layer, DESC_ORI_TABLE]), MemLoc.GM),
            ori_table.layout,
        )
        p_slots_l = _ptr_view(dt.int64(desc_gm[layer, DESC_P_SLOTS]), (rows,), dt.int64)
        ori_l = make_tensor(
            make_pointer(dt.uint8, ori_addr, MemLoc.GM),
            make_layout(ori_proto.shape, stride=(ori_stride_l, 544, 544, 1)),
        )
        ori_pages = dt.int64(ori_proto.shape[0])
        p_gap_l = (ori_stride_l - dt.int64(69632)) // dt.int64(32)
        p_span_u32_l = (
            ori_pages * dt.int64(69632)
            + (ori_stride_l - dt.int64(69632)) * (ori_pages - dt.int64(1))
        ) // dt.int64(32)
        sinks_l = _ptr_view(dt.int64(desc_gm[layer, DESC_SINKS]), (8,), dt.float32)

        set_mmad_direction("n")
        set_fp32_mode()
        enable_fp8()

        # Stage 1: R21 Projection (with preloaded QKV_a in L1 offset 0!).
        # When head_mla_only=True, Layer 0 skips R21 and signals MLA_FRONT_ARRIVE so mla_body
        # runs with zero global_sync_all() and full AIC WO_A preload overlap for layer > 0!
        if dsl.const_expr(head_mla_only):
            if layer > 0:
                wqkv_l = _ptr_view(dt.int64(desc_gm[layer, DESC_WQKV]), (QKV_WIDTH * H_DIM,), dt.uint8)
                wqkv_sf_l = _ptr_view(dt.int64(desc_gm[layer, DESC_WQKV_SF]), (32, 112, 80), dt.uint8)
                q_gamma_l = _ptr_view(dt.int64(desc_gm[layer, DESC_Q_GAMMA]), (Q_A_WIDTH,), dt.bfloat16)
                kv_gamma_l = _ptr_view(dt.int64(desc_gm[layer, DESC_KV_GAMMA]), (SWA_KV_WIDTH,), dt.bfloat16)
                wqb_l = _ptr_view(dt.int64(desc_gm[layer, DESC_WQB]), (Q_OUT_WIDTH * Q_A_WIDTH,), dt.uint8)
                wqb_sf_l = _ptr_view(dt.int64(desc_gm[layer, DESC_WQB_SF]), (Q_OUT_WIDTH, Q_A_WIDTH // 32), dt.uint8)
                p_cache_l = make_tensor(make_pointer(dt.uint8, ori_addr, MemLoc.GM), make_layout((p_span_u32_l, 32)))
                proj_pre(
                    px, px_sf, wqkv_l, wqkv_sf_l, q_gamma_l, kv_gamma_l, wqb_l, wqb_sf_l,
                    p_cos, p_sin, p_slots_l, p_cache_l, p_combined, p_scale_staging,
                    p_q_quant, p_q_scale, p_q_norm, p_query, p_gap_l, p_q_eps, p_kv_eps,
                )
            else:
                if is_aiv():
                    vec_sync_block_arrive(PIPE.MTE3, MLA_FRONT_ARRIVE, mode=0)
            onchip_rewind(reset_sync_id=False)
        else:
            wqkv_l = _ptr_view(dt.int64(desc_gm[layer, DESC_WQKV]), (QKV_WIDTH * H_DIM,), dt.uint8)
            wqkv_sf_l = _ptr_view(dt.int64(desc_gm[layer, DESC_WQKV_SF]), (32, 112, 80), dt.uint8)
            q_gamma_l = _ptr_view(dt.int64(desc_gm[layer, DESC_Q_GAMMA]), (Q_A_WIDTH,), dt.bfloat16)
            kv_gamma_l = _ptr_view(dt.int64(desc_gm[layer, DESC_KV_GAMMA]), (SWA_KV_WIDTH,), dt.bfloat16)
            wqb_l = _ptr_view(dt.int64(desc_gm[layer, DESC_WQB]), (Q_OUT_WIDTH * Q_A_WIDTH,), dt.uint8)
            wqb_sf_l = _ptr_view(dt.int64(desc_gm[layer, DESC_WQB_SF]), (Q_OUT_WIDTH, Q_A_WIDTH // 32), dt.uint8)
            p_cache_l = make_tensor(make_pointer(dt.uint8, ori_addr, MemLoc.GM), make_layout((p_span_u32_l, 32)))
            proj_pre(
                px, px_sf, wqkv_l, wqkv_sf_l, q_gamma_l, kv_gamma_l, wqb_l, wqb_sf_l,
                p_cos, p_sin, p_slots_l, p_cache_l, p_combined, p_scale_staging,
                p_q_quant, p_q_scale, p_q_norm, p_query, p_gap_l, p_q_eps, p_kv_eps,
            )
            onchip_rewind(reset_sync_id=False)

        wa_l = make_tensor(
            make_pointer(dt.float8_e4m3fn, dt.int64(desc_gm[layer, DESC_WA]), MemLoc.GM),
            make_layout((1, 4096, 1024)),
            data_format="nz",
        )
        sa_l = _ptr_view(dt.int64(desc_gm[layer, DESC_SA]), (1, 64, 1024, 2), dt.uint8)
        wb_l = make_tensor(
            make_pointer(dt.float8_e4m3fn, dt.int64(desc_gm[layer, DESC_WB]), MemLoc.GM),
            make_layout((1024, 5120)),
            data_format="nz",
        )
        sb_l = _ptr_view(dt.int64(desc_gm[layer, DESC_SB]), (16, 5120, 2), dt.uint8)

        fn_l = _ptr_view(dt.int64(desc_gm[layer, DESC_FN]), (24, 4 * H_DIM), dt.float32)
        sc_l = _ptr_view(dt.int64(desc_gm[layer, DESC_SC]), (3,), dt.float32)
        bs_l = _ptr_view(dt.int64(desc_gm[layer, DESC_BS]), (24,), dt.float32)
        gamma_l = _ptr_view(dt.int64(desc_gm[layer, DESC_GAMMA]), (H_DIM,), dt.bfloat16)

        n1_gw_l = _ptr_view(dt.int64(desc_gm[layer, DESC_N1_GW]), (experts, H_DIM), dt.bfloat16)
        n1_text_l = _ptr_view(dt.int64(desc_gm[layer, DESC_N1_TEXT]), (experts,), dt.float32)
        n1_visual_l = _ptr_view(dt.int64(desc_gm[layer, DESC_N1_VISUAL]), (experts,), dt.float32)
        n1_a_l = _ptr_view(dt.int64(desc_gm[layer, DESC_N1_A]), (N_UP * H_DIM,), dt.uint8)
        n1_sa_l = _ptr_view(dt.int64(desc_gm[layer, DESC_N1_SA]), (N_UP * (H_DIM // 32),), dt.uint8)

        w13_l = _ptr_view(dt.int64(desc_gm[layer, DESC_W13]), (experts * N_UP * H_DIM // 2,), dt.uint8)
        s13_l = _ptr_view(dt.int64(desc_gm[layer, DESC_S13]), (experts * N_UP * (H_DIM // 32),), dt.uint8)
        w2_l = _ptr_view(dt.int64(desc_gm[layer, DESC_W2]), (experts * (H_DIM // DN_BIG) * DN_TILE_BYTES,), dt.uint8)
        s2_l = _ptr_view(dt.int64(desc_gm[layer, DESC_S2]), (experts * H_DIM * (KP // 32),), dt.uint8)
        z_l = _ptr_view(dt.int64(desc_gm[layer, DESC_Z]), (H_DIM * KP,), dt.uint8)
        sz_l = _ptr_view(dt.int64(desc_gm[layer, DESC_SZ]), (H_DIM * (KP // 32),), dt.uint8)

        fn2_l = _ptr_view(dt.int64(desc_gm[layer, DESC_FN2]), (24, 4 * H_DIM), dt.float32)
        sc2_l = _ptr_view(dt.int64(desc_gm[layer, DESC_SC2]), (3,), dt.float32)
        bs2_l = _ptr_view(dt.int64(desc_gm[layer, DESC_BS2]), (24,), dt.float32)
        gamma2_l = _ptr_view(dt.int64(desc_gm[layer, DESC_GAMMA2]), (H_DIM,), dt.bfloat16)

        res_in_addr = head_res_in_ptr
        if layer > 0:
            if dsl.const_expr(tail_boundary_moe):
                if layer + 1 == n_layers:
                    res_in_addr = out_res_ptr
                elif (layer & dt.int64(1)) == 1:
                    res_in_addr = res_ping_ptr
                else:
                    res_in_addr = res_pong_ptr
            else:
                if (layer & dt.int64(1)) == 1:
                    res_in_addr = res_ping_ptr
                else:
                    res_in_addr = res_pong_ptr
        res_out_addr = out_res_ptr
        if dsl.const_expr(tail_boundary_moe):
            if layer + 2 < n_layers:
                if (layer & dt.int64(1)) == 0:
                    res_out_addr = res_ping_ptr
                else:
                    res_out_addr = res_pong_ptr
        else:
            if layer + 1 < n_layers:
                if (layer & dt.int64(1)) == 0:
                    res_out_addr = res_ping_ptr
                else:
                    res_out_addr = res_pong_ptr
        res_in_l = _ptr_view(res_in_addr, (rows, 4, H_DIM), dt.bfloat16)
        res_out_l = _ptr_view(res_out_addr, (rows, 4, H_DIM), dt.bfloat16)

        # Stage 2: Preload WO_A into L1 + Native MLA.
        pre_a = Buffer(MemLoc.L1, dt.float8_e4m3fn, make_layout((1024, 32)), data_format="nz")
        pre_s = Buffer(MemLoc.L1, dt.float8_e8m0, make_layout((128, 32)), data_format="nz")
        if is_aic():
            if core < TRACK_OWNERS:
                mem_copy(
                    pre_a,
                    tile_slice(wa_l.reshape(4096, 1024), (1024, 32), (0, core)),
                    options=copy_options(l2_cache_ctl=4),
                )
                scale_tile = (
                    sa_l.view(dtype=dt.float8_e8m0)
                    .reshape(64, 1024, 2)[0:64, core * 32 : (core + 1) * 32, 0:2]
                    .permute(0, 2, 1)
                    .flatten(0, 1)
                )
                mem_copy(pre_s, scale_tile, options=copy_options(l2_cache_ctl=4))

        mla_q_addr = p_query_ptr
        if dsl.const_expr(head_mla_only):
            if layer == 0:
                mla_q_addr = head_query_ptr
        mla_q = _ptr_view(
            mla_q_addr,
            (rows * 8, 512),
            dt.bfloat16,
        )
        set_mmad_direction("n")
        set_fp32_mode()
        enable_fp8()
        c_idx_v = cmp_idx.view(6, 512) if dsl.const_expr(has_cmp) else None
        c_len_v = cmp_lengths.view(6) if dsl.const_expr(has_cmp) else None
        mla_body(
            o_gm.view(rows * 8, 512),
            mla_q,
            sinks_l.view(1, 8),
            ori_l,
            ori_table_l,
            workspace,
            cmp,
            cmp_table,
            c_idx_v,
            ori_idx.view(rows, ori_width),
            cu.view(1, 2),
            ori_lengths.view(rows),
            c_len_v,
            metadata,
            attn_scale,
            attn_batch,
            address,
        )
        global_sync_all()
        onchip_rewind(reset_sync_id=False)
        pre_a = Buffer(MemLoc.L1, dt.float8_e4m3fn, make_layout((1024, 32)), data_format="nz")
        pre_s = Buffer(MemLoc.L1, dt.float8_e8m0, make_layout((128, 32)), data_format="nz")

        # Stage 3: W4A.
        w4a(
            o_gm, cos_gm, sin_gm, wa_l, sa_l, wb_l, sb_l, xf, xs, mid, mf, ms,
            win, rank, res_in_l, pre, post, comb, fn_l, sc_l, bs_l, gamma_l,
            mhc_scr, nres, npre, npost, ncomb, ybf, yfp8, ysf, neps, heps,
            n1_gw_l, n1_text_l, n1_visual_l, n1_img, n1_a_l, n1_sa_l, n1_mult,
            n1_logits, n1_ids, n1_prob, n1_meta, n1_xfp4, n1_sxfp4, n1_gu_s,
            pre_a=pre_a, pre_s=pre_s,
        )

        # Stage 4: FP4 MoE.
        onchip_rewind(reset_sync_id=True)
        fp4(
            n1_ids, yfp8, ysf, n1_xfp4, n1_sxfp4, w13_l, s13_l, gu4, q4, sf4,
            w2_l, s2_l, part24, n1_prob, n1_a_l, n1_sa_l, n1_gu_s, q_s, sf_s,
            z_l, sz_l, shared, n1_meta, ybf, n1_gw_l, n1_logits, n1_text_l,
            n1_visual_l, n1_img, n1_mult,
            gated=True, fast_gate=spec.fp4_moe.fast_gate, pre_gated=True, n1_full=True,
            window=win, rank_id=rank, wave0_push=True,
        )
        if is_aic():
            cube_pipe_barrier(PIPE.ALL)
        if is_aiv():
            vec_pipe_barrier(PIPE.MTE3)
            p8_sync = BlockSync("all_vec_to_vec", flag_id=W4B_P8_SYNC)
            p8_sync.arrive(PIPE.MTE3)
            p8_sync.wait(PIPE.S)
        onchip_rewind()

        # Stage 5: CONCURRENT W4B (on 64 AIVs, ~10 us) || Next-Layer QKV_a L1 Prefetch (on 32 AICs)!
        if dsl.const_expr(tail_boundary_moe):
            if layer + 1 < n_layers:
                w4b(
                    part24, shared, moe_out, n1_prob, n1_mult, win, rank,
                    nres, npre, npost, ncomb, fn2_l, sc2_l, bs2_l, gamma2_l,
                    mhc_scr, res_out_l, pre, post, comb, next_y, px, px_sf,
                    neps2, heps2, spec.w4b_mhc_mode,
                )
                if is_aic():
                    if core < TRACK_OWNERS:
                        b1_pre = Buffer(MemLoc.L1, dt.float8_e4m3fn, make_layout((preload_chunks, 112, 512)))
                        sb1_pre = Buffer(MemLoc.L1, dt.float8_e8m0, make_layout((80, 112)))
                        w_n = dt.int64(desc_gm[layer + 1, DESC_WQKV])
                        ws_n = dt.int64(desc_gm[layer + 1, DESC_WQKV_SF])
                        mem_copy(
                            sb1_pre.permute(1, 0),
                            _gm_1d(ws_n + core * 112 * 80, 112 * 80, dt.float8_e8m0).reshape(112, 80),
                            options=copy_options(l2_cache_ctl=4),
                        )
                        for kc in range_constexpr(preload_chunks):
                            mem_copy(
                                from_tensor(
                                    b1_pre, dt.uint8, make_layout((112 * 512,)), offset=kc * 112 * 512, data_format="nd"
                                ),
                                _gm_1d(w_n + (core * 5 + kc) * 112 * 512, 112 * 512, dt.uint8),
                                options=copy_options(l2_cache_ctl=4),
                            )
            else:
                w4b_tail(
                    part24, shared, moe_out, n1_prob, n1_mult, win, rank,
                    nres, npre, npost, ncomb, fn2_l, sc2_l, bs2_l, gamma2_l,
                    mhc_scr, res_out_l, pre, post, comb, next_y, px, px_sf,
                    neps2, heps2, -1,
                )
        else:
            w4b(
                part24, shared, moe_out, n1_prob, n1_mult, win, rank,
                nres, npre, npost, ncomb, fn2_l, sc2_l, bs2_l, gamma2_l,
                mhc_scr, res_out_l, pre, post, comb, next_y, px, px_sf,
                neps2, heps2, spec.w4b_mhc_mode,
            )
            if is_aic():
                if core < TRACK_OWNERS:
                    if layer + 1 < n_layers:
                        b1_pre = Buffer(MemLoc.L1, dt.float8_e4m3fn, make_layout((preload_chunks, 112, 512)))
                        sb1_pre = Buffer(MemLoc.L1, dt.float8_e8m0, make_layout((80, 112)))
                        w_n = dt.int64(desc_gm[layer + 1, DESC_WQKV])
                        ws_n = dt.int64(desc_gm[layer + 1, DESC_WQKV_SF])
                        mem_copy(
                            sb1_pre.permute(1, 0),
                            _gm_1d(ws_n + core * 112 * 80, 112 * 80, dt.float8_e8m0).reshape(112, 80),
                            options=copy_options(l2_cache_ctl=4),
                        )
                        for kc in range_constexpr(preload_chunks):
                            mem_copy(
                                from_tensor(
                                    b1_pre, dt.uint8, make_layout((112 * 512,)), offset=kc * 112 * 512, data_format="nd"
                                ),
                                _gm_1d(w_n + (core * 5 + kc) * 112 * 512, 112 * 512, dt.uint8),
                                options=copy_options(l2_cache_ctl=4),
                            )
        global_sync_all()
        onchip_rewind(reset_sync_id=True)

    @kernel(schedmode=1)
    def decode_group_kernel(
        o_gm: Tensor, cos_gm: Tensor, sin_gm: Tensor, xf: Tensor, xs: Tensor,
        mid: Tensor, mf: Tensor, ms: Tensor, win: Tensor, rank: dt.uint64,
        pre: Tensor, post: Tensor, comb: Tensor, mhc_scr: Tensor,
        nres: Tensor, npre: Tensor, npost: Tensor, ncomb: Tensor,
        ybf: Tensor, yfp8: Tensor, ysf: Tensor, neps: dt.float32, heps: dt.float32,
        n1_img: Tensor, n1_mult: dt.float32, n1_logits: Tensor, n1_ids: Tensor,
        n1_prob: Tensor, n1_meta: Tensor, n1_xfp4: Tensor, n1_sxfp4: Tensor, n1_gu_s: Tensor,
        gu4: Tensor, q4: Tensor, sf4: Tensor, part24: Tensor, q_s: Tensor, sf_s: Tensor,
        shared: Tensor, moe_out: Tensor, next_y: Tensor, px: Tensor, px_sf: Tensor,
        neps2: dt.float32, heps2: dt.float32,
        head_query: Tensor, ori_proto: Tensor, ori_idx: Tensor, ori_table: Tensor, ori_lengths: Tensor,
        cu: Tensor, metadata: Tensor, workspace: Tensor, cmp: Tensor, cmp_idx: Tensor,
        cmp_table: Tensor, cmp_lengths: Tensor, attn_scale: dt.float32, attn_batch: dt.int32, address: Tensor,
        p_cos: Tensor, p_sin: Tensor, p_slots: Tensor, p_cache_proto: Tensor,
        p_combined: Tensor, p_scale_staging: Tensor, p_q_quant: Tensor, p_q_scale: Tensor,
        p_q_norm: Tensor, p_query: Tensor, p_gap: dt.int64, p_q_eps: dt.float32, p_kv_eps: dt.float32,
        desc_gm: Tensor, n_layers: dt.int64,
        head_res_in_ptr: dt.int64, res_ping_ptr: dt.int64, res_pong_ptr: dt.int64,
        out_res_ptr: dt.int64, head_query_ptr: dt.int64, p_query_ptr: dt.int64,
    ):
        core = dt.int64(get_block_idx())
        s_next_qkv = BlockSync("all_vec_to_cube", flag_id=GROUP_NEXT_QKV)

        # If head_mla_only=False, prefetch Layer 0's QKV_a into L1 offset 0 once before entering the loop.
        if dsl.const_expr(not head_mla_only):
            if is_aic():
                if core < TRACK_OWNERS:
                    b1_pre0 = Buffer(MemLoc.L1, dt.float8_e4m3fn, make_layout((preload_chunks, 112, 512)))
                    sb1_pre0 = Buffer(MemLoc.L1, dt.float8_e8m0, make_layout((80, 112)))
                    w_0 = dt.int64(desc_gm[dt.int64(0), DESC_WQKV])
                    ws_0 = dt.int64(desc_gm[dt.int64(0), DESC_WQKV_SF])
                    mem_copy(
                        sb1_pre0.permute(1, 0),
                        _gm_1d(ws_0 + core * 112 * 80, 112 * 80, dt.float8_e8m0).reshape(112, 80),
                        options=copy_options(l2_cache_ctl=4),
                    )
                    for kc in range_constexpr(preload_chunks):
                        mem_copy(
                            from_tensor(
                                b1_pre0, dt.uint8, make_layout((112 * 512,)), offset=kc * 112 * 512, data_format="nd"
                            ),
                            _gm_1d(w_0 + (core * 5 + kc) * 112 * 512, 112 * 512, dt.uint8),
                            options=copy_options(l2_cache_ctl=4),
                        )
            global_sync_all()
            onchip_rewind(reset_sync_id=True)

        # Single 1x dynamic loop body handles ANY N >= 1 layers with tiny I-cache & 1x compile time!
        for layer_idx in dsl.range(n_layers):
            _run_one_layer(
                dt.int64(layer_idx), False, True, True, core, s_next_qkv,
                o_gm, cos_gm, sin_gm, xf, xs, mid, mf, ms, win, rank,
                pre, post, comb, mhc_scr, nres, npre, npost, ncomb,
                ybf, yfp8, ysf, neps, heps, n1_img, n1_mult, n1_logits, n1_ids,
                n1_prob, n1_meta, n1_xfp4, n1_sxfp4, n1_gu_s, gu4, q4, sf4,
                part24, q_s, sf_s, shared, moe_out, next_y, px, px_sf, neps2, heps2,
                ori_proto, ori_idx, ori_table, ori_lengths, cu, metadata, workspace,
                cmp, cmp_idx, cmp_table, cmp_lengths, attn_scale, attn_batch, address,
                p_cos, p_sin, p_slots, p_cache_proto, p_combined, p_scale_staging,
                p_q_quant, p_q_scale, p_q_norm, p_query, p_gap, p_q_eps, p_kv_eps,
                desc_gm, n_layers,
                head_res_in_ptr, res_ping_ptr, res_pong_ptr, out_res_ptr, head_query_ptr, p_query_ptr,
            )

    @host
    def launch_group(
        o_gm: Tensor, cos_gm: Tensor, sin_gm: Tensor, xf: Tensor, xs: Tensor,
        mid: Tensor, mf: Tensor, ms: Tensor, win: Tensor, rank: dt.uint64,
        pre: Tensor, post: Tensor, comb: Tensor, mhc_scr: Tensor,
        nres: Tensor, npre: Tensor, npost: Tensor, ncomb: Tensor,
        ybf: Tensor, yfp8: Tensor, ysf: Tensor, neps: dt.float32, heps: dt.float32,
        n1_img: Tensor, n1_mult: dt.float32, n1_logits: Tensor, n1_ids: Tensor,
        n1_prob: Tensor, n1_meta: Tensor, n1_xfp4: Tensor, n1_sxfp4: Tensor, n1_gu_s: Tensor,
        gu4: Tensor, q4: Tensor, sf4: Tensor, part24: Tensor, q_s: Tensor, sf_s: Tensor,
        shared: Tensor, moe_out: Tensor, next_y: Tensor, px: Tensor, px_sf: Tensor,
        neps2: dt.float32, heps2: dt.float32,
        head_query: Tensor, ori_proto: Tensor, ori_idx: Tensor, ori_table: Tensor, ori_lengths: Tensor,
        cu: Tensor, metadata: Tensor, workspace: Tensor, cmp: Tensor, cmp_idx: Tensor,
        cmp_table: Tensor, cmp_lengths: Tensor, attn_scale: dt.float32, attn_batch: dt.int32, address: Tensor,
        p_cos: Tensor, p_sin: Tensor, p_slots: Tensor, p_cache_proto: Tensor,
        p_combined: Tensor, p_scale_staging: Tensor, p_q_quant: Tensor, p_q_scale: Tensor,
        p_q_norm: Tensor, p_query: Tensor, p_gap: dt.int64, p_q_eps: dt.float32, p_kv_eps: dt.float32,
        desc_gm: Tensor, n_layers: dt.int64,
        head_res_in_ptr: dt.int64, res_ping_ptr: dt.int64, res_pong_ptr: dt.int64,
        out_res_ptr: dt.int64, head_query_ptr: dt.int64, p_query_ptr: dt.int64,
    ):
        decode_group_kernel[resident_aic](
            o_gm, cos_gm, sin_gm, xf, xs, mid, mf, ms, win, rank,
            pre, post, comb, mhc_scr, nres, npre, npost, ncomb,
            ybf, yfp8, ysf, neps, heps, n1_img, n1_mult, n1_logits, n1_ids,
            n1_prob, n1_meta, n1_xfp4, n1_sxfp4, n1_gu_s, gu4, q4, sf4,
            part24, q_s, sf_s, shared, moe_out, next_y, px, px_sf, neps2, heps2,
            head_query, ori_proto, ori_idx, ori_table, ori_lengths, cu, metadata,
            workspace, cmp, cmp_idx, cmp_table, cmp_lengths, attn_scale, attn_batch, address,
            p_cos, p_sin, p_slots, p_cache_proto, p_combined, p_scale_staging,
            p_q_quant, p_q_scale, p_q_norm, p_query, p_gap, p_q_eps, p_kv_eps,
            desc_gm, n_layers,
            head_res_in_ptr, res_ping_ptr, res_pong_ptr, out_res_ptr, head_query_ptr, p_query_ptr,
        )

    compile_specs = (
        w4a_specs[0], w4a_specs[1], w4a_specs[2], w4a_specs[7], w4a_specs[8],
        w4a_specs[9], w4a_specs[10], w4a_specs[11], w4a_specs[12], w4a_specs[13],
        w4a_specs[15], w4a_specs[16], w4a_specs[17], w4a_specs[22],
        w4a_specs[23], w4a_specs[24], w4a_specs[25], w4a_specs[26],
        w4a_specs[27], w4a_specs[28], w4a_specs[29], w4a_specs[30], w4a_specs[31],
        w4a_specs[35], w4a_specs[38], w4a_specs[39], w4a_specs[40],
        w4a_specs[41], w4a_specs[42], w4a_specs[43], w4a_specs[44], w4a_specs[45],
        w4b_specs[2], w4b_specs[3], w4b_specs[4], w4b_specs[7], w4b_specs[8], w4b_specs[9],
        w4b_specs[12], w4b_specs[13], w4b_specs[22], w4b_specs[23], w4b_specs[24],
        w4b_specs[25], w4b_specs[26],
        mla_specs[0], mla_specs[1], mla_specs[2], mla_specs[3], mla_specs[4],
        mla_specs[6], mla_specs[7], mla_specs[8], mla_specs[9], mla_specs[10],
        mla_specs[11], mla_specs[12], mla_specs[13], mla_specs[14], mla_specs[15],
        proj_specs[8], proj_specs[9], proj_specs[10], proj_specs[11],
        proj_specs[12], proj_specs[13], proj_specs[14], proj_specs[15],
        proj_specs[16], proj_specs[17], proj_specs[18], proj_specs[19], proj_specs[20],
        desc_spec, dt.int64,
        dt.int64, dt.int64, dt.int64, dt.int64, dt.int64, dt.int64,
    )
    return dsl.compile(launch_group, *compile_specs)
