# SPDX-License-Identifier: Apache-2.0
"""Single-launch native composition of TP8 decode stages."""

from dataclasses import fields
from functools import cache
from typing import TYPE_CHECKING

from .._internal.sync_contract import MLA_POST_O_FENCE, W4B_DOWN_AIC2VEC, W4B_P8_SYNC
from .spec import (
    BackEndKind,
    ConsumerShortFrontBundle,
    FrontEndKind,
    FusedAttentionBundle,
    FusedLayerResult,
    FusedLayerSpec,
    FusedMHCBundle,
    FusedMoEBundle,
    MHCInputs,
    R21FrontBundle,
)

if TYPE_CHECKING:
    from ..comm import UbMemWindowContext


def _tensor_fields(bundle) -> tuple:
    return tuple(getattr(bundle, field.name) for field in fields(bundle))


def _w4b_tensor_specs(spec: FusedLayerSpec) -> tuple:
    import cannbotdsl as dsl
    from cannbotdsl import dtypes as dt

    from ..moe.fp4_moe import (
        DN_BIG,
        DN_TILE_BYTES,
        DSPARK_EXPERTS,
        DSPARK_ROUTES,
        KP,
        N_UP,
        TARGET_EXPERTS,
        TARGET_ROUTES,
    )

    if spec.back_end is not BackEndKind.W4A_N1_FULL:
        return (*(None,) * 25, dt.float32, dt.float32)
    rows = spec.num_tokens
    experts = DSPARK_EXPERTS if rows == 5 else TARGET_EXPERTS
    routes = DSPARK_ROUTES if rows == 5 else TARGET_ROUTES
    slices = spec.fp4_moe.slices
    hidden = 5120
    gsf_bytes = (hidden // 64) * spec.w4b_gsf_stride * 2
    sp = dsl.TensorSpec
    return (
        sp((experts * N_UP * hidden // 2,), dt.uint8),
        sp((experts * N_UP * (hidden // 32),), dt.uint8),
        sp((routes * rows * slices, N_UP), dt.bfloat16),
        sp((routes * 16, KP // 2), dt.uint8),
        sp((routes * 16, 32), dt.uint8),
        sp((experts * (hidden // DN_BIG) * DN_TILE_BYTES,), dt.uint8),
        sp((experts * hidden * (KP // 32),), dt.uint8),
        sp((4 * rows, hidden), dt.bfloat16),
        sp((rows, KP), dt.uint8),
        sp((rows, KP // 32), dt.uint8),
        sp((hidden * KP,), dt.uint8),
        sp((hidden * (KP // 32),), dt.uint8),
        sp((rows, hidden), dt.bfloat16),
        sp((rows, hidden), dt.bfloat16),
        sp((24, 4 * hidden), dt.float32),
        sp((3,), dt.float32),
        sp((24,), dt.float32),
        sp((hidden,), dt.bfloat16),
        sp((rows, 4, hidden), dt.bfloat16),
        sp((rows, 4), dt.float32),
        sp((rows, 4), dt.float32),
        sp((rows, 4, 4), dt.float32),
        sp((rows, hidden), dt.bfloat16),
        sp((rows, hidden), dt.float8_e4m3fn),
        sp((gsf_bytes,), dt.uint8),
        dt.float32,
        dt.float32,
    )


@cache
def compile_fused_decode_layer(spec: FusedLayerSpec):
    """Compile one device kernel for the selected front end and back end.

    The CANNBotDSL ABI removes optional parameters whose TensorSpec is None.
    Remaining arguments retain their order across host and device signatures.
    """
    import torch

    from .._internal import ascendc
    from ..moe.config import FP4MoEConfig

    _key = (
        spec.num_tokens,
        spec.front_end,
        spec.back_end,
        spec.swa_only,
        spec.quant_mode,
        spec.projection_stride,
        spec.w4b_mhc_mode,
        spec.w4b_gsf_stride,
        spec.w4a_plinear,
        spec.w4a_front_prefetch,
        spec.n1_sh_early,
        spec.w4b_zb_ll,
        spec.fp4_moe,
        spec.poll_pause_cycles,
    )
    _LAYER_TAGS = {
        (6, FrontEndKind.R21_MLA, BackEndKind.W4A_N1_FULL, True, 1, 6, -1, 6, True, True, False, False, FP4MoEConfig(), 8): "layer_l0_swa_bnd",
        (6, FrontEndKind.R21_MLA, BackEndKind.W4A_N1_FULL, True, 1, 32, 2, 6, True, True, False, False, FP4MoEConfig(), 8): "layer_l1_swa_s32",
        (6, FrontEndKind.R21_MLA, BackEndKind.W4A_N1_FULL, True, 1, 6, 2, 6, True, True, False, False, FP4MoEConfig(), 8): "layer_l1_swa_s6",
        (6, FrontEndKind.MLA_ONLY, BackEndKind.W4A_N1_FULL, False, 1, 6, 2, 6, True, True, False, False, FP4MoEConfig(), 8): "layer_mla_only_cont",
        (6, FrontEndKind.MLA_ONLY, BackEndKind.W4A_N1_FULL, False, 1, 6, -1, 6, True, True, False, False, FP4MoEConfig(), 8): "layer_mla_only_bnd",
        (6, FrontEndKind.SOURCE_CONSUMER_SHORT, BackEndKind.W4A_N1_FULL, False, 1, 6, 2, 6, True, True, False, False, FP4MoEConfig(), 8): "layer_c1_short",
    }
    tag = _LAYER_TAGS.get(_key)
    if tag is not None and (spec.front_end is not FrontEndKind.SOURCE_CONSUMER_SHORT or spec.consumer_dtype == torch.int64):
        aot = ascendc.program(tag)
        if aot is not None:
            return aot
    import cannbotdsl as dsl
    from cannbotdsl import (
        PIPE,
        Buffer,
        MemLoc,
        Tensor,
        copy_options,
        get_block_idx,
        host,
        is_aic,
        is_aiv,
        kernel,
        mem_copy,
    )
    from cannbotdsl import dtypes as dt
    from cannbotdsl.ops.sync import BlockSync, cube_pipe_barrier, cube_sync_all, global_sync_all, onchip_rewind, vec_pipe_barrier, vec_sync_all, vec_sync_block_arrive, vec_sync_block_wait
    from cannbotdsl.tensor import make_layout, tile_slice

    from ..attention.qsmla_n8_dsl import build_mla_decode_stage, mla_tensor_specs
    from ..attention.r21_projection import build_r21_projection_stage, r21_projection_tensor_specs
    from ..attention.source_consumer import build_source_consumer_short_stage
    from ..moe.fp4_moe import build_fp4_moe_stage
    from .w4a import build_w4a_stage, w4a_tensor_specs
    from .w4b import build_w4b_stage

    has_mla = spec.front_end is not FrontEndKind.NONE
    has_r21 = spec.front_end is FrontEndKind.R21_MLA
    is_short = spec.front_end is FrontEndKind.SOURCE_CONSUMER_SHORT
    full = spec.back_end is BackEndKind.W4A_N1_FULL
    has_cmp = not spec.swa_only
    rows = spec.num_tokens
    ori_width = 256 if rows == 5 else 128
    addr_mode = "compact32" if has_cmp else "swa32"
    projection_specs = (*(None,) * 18, dt.int64, dt.float32, dt.float32)
    short_specs = (None,) * 5
    projection = short_consumer = mla = fp4 = w4b = None
    mla_specs = (*(None,) * 13, dt.float32, dt.int32, None)
    if has_mla:
        mla = build_mla_decode_stage(has_cmp, addr_mode, wait_front_event=has_r21)
        original = mla_tensor_specs(has_cmp, True, has_cmp, False, addr_mode)
        mla_specs = tuple(
            (None if is_short and i in (0, 11, 13) else tensor_spec)
            for i, tensor_spec in enumerate(original)
            if i not in (5, 14)
        )
    if has_r21:
        projection = build_r21_projection_stage(rows, spec.projection_stride, has_cmp)
        projection_specs = r21_projection_tensor_specs(rows, spec.projection_stride)
    if is_short:
        short_consumer, specs = build_source_consumer_short_stage(
            spec.consumer_pages,
            spec.consumer_pitch,
            spec.consumer_capacity,
            spec.consumer_dtype,
            spec.projection_stride,
        )
        projection_specs, short_specs = specs[:21], specs[21:]
    w4a = build_w4a_stage(spec, after_mla=has_mla)
    if full:
        fp4 = build_fp4_moe_stage(spec)
        w4b = build_w4b_stage(spec)

    @kernel(schedmode=1)
    def decode_kernel(
        o_gm: Tensor,
        cos_gm: Tensor,
        sin_gm: Tensor,
        wa: Tensor,
        sa: Tensor,
        wb: Tensor,
        sb: Tensor,
        xf: Tensor,
        xs: Tensor,
        mid: Tensor,
        mf: Tensor,
        ms: Tensor,
        win: Tensor,
        rank: dt.uint64,
        res: Tensor,
        pre: Tensor,
        post: Tensor,
        comb: Tensor,
        fn: Tensor,
        sc: Tensor,
        bs: Tensor,
        gamma: Tensor,
        mhc_scr: Tensor,
        nres: Tensor,
        npre: Tensor,
        npost: Tensor,
        ncomb: Tensor,
        ybf: Tensor,
        yfp8: Tensor,
        ysf: Tensor,
        neps: dt.float32,
        heps: dt.float32,
        n1_gw: Tensor,
        n1_text: Tensor,
        n1_visual: Tensor,
        n1_img: Tensor,
        n1_a: Tensor,
        n1_sa: Tensor,
        n1_mult: dt.float32,
        n1_logits: Tensor,
        n1_ids: Tensor,
        n1_prob: Tensor,
        n1_meta: Tensor,
        n1_xfp4: Tensor,
        n1_sxfp4: Tensor,
        n1_gu_s: Tensor,
        w13: Tensor,
        s13: Tensor,
        gu4: Tensor,
        q4: Tensor,
        sf4: Tensor,
        w2: Tensor,
        s2: Tensor,
        part24: Tensor,
        q_s: Tensor,
        sf_s: Tensor,
        z: Tensor,
        sz: Tensor,
        shared: Tensor,
        moe_out: Tensor,
        fn2: Tensor,
        sc2: Tensor,
        bs2: Tensor,
        gamma2: Tensor,
        next_res: Tensor,
        next_pre: Tensor,
        next_post: Tensor,
        next_comb: Tensor,
        next_y: Tensor,
        next_fp8: Tensor,
        next_gsf: Tensor,
        neps2: dt.float32,
        heps2: dt.float32,
        query: Tensor,
        ori: Tensor,
        ori_idx: Tensor,
        ori_table: Tensor,
        ori_lengths: Tensor,
        sinks: Tensor,
        cu: Tensor,
        metadata: Tensor,
        workspace: Tensor,
        cmp: Tensor,
        cmp_idx: Tensor,
        cmp_table: Tensor,
        cmp_lengths: Tensor,
        attn_scale: dt.float32,
        attn_batch: dt.int32,
        address: Tensor,
        px: Tensor,
        px_sf: Tensor,
        wqkv: Tensor,
        wqkv_sf: Tensor,
        q_gamma: Tensor,
        kv_gamma: Tensor,
        wqb: Tensor,
        wqb_sf: Tensor,
        p_cos: Tensor,
        p_sin: Tensor,
        p_slots: Tensor,
        p_cache: Tensor,
        p_combined: Tensor,
        p_scale_staging: Tensor,
        p_q_quant: Tensor,
        p_q_scale: Tensor,
        p_q_norm: Tensor,
        p_query: Tensor,
        p_gap: dt.int64,
        p_q_eps: dt.float32,
        p_kv_eps: dt.float32,
        short_positions: Tensor,
        short_cu: Tensor,
        short_used: Tensor,
        short_indices: Tensor,
        short_lengths: Tensor,
    ):
        if dsl.const_expr(has_r21):
            projection(
                px,
                px_sf,
                wqkv,
                wqkv_sf,
                q_gamma,
                kv_gamma,
                wqb,
                wqb_sf,
                p_cos,
                p_sin,
                p_slots,
                p_cache,
                p_combined,
                p_scale_staging,
                p_q_quant,
                p_q_scale,
                p_q_norm,
                p_query,
                p_gap,
                p_q_eps,
                p_kv_eps,
            )
            onchip_rewind(reset_sync_id=False)
        if dsl.const_expr(is_short):
            short_consumer(
                px,
                px_sf,
                wqkv,
                wqkv_sf,
                q_gamma,
                kv_gamma,
                wqb,
                wqb_sf,
                p_cos,
                p_sin,
                p_slots,
                p_cache,
                p_combined,
                p_scale_staging,
                p_q_quant,
                p_q_scale,
                p_q_norm,
                p_query,
                p_gap,
                p_q_eps,
                p_kv_eps,
                short_positions,
                short_cu,
                short_used,
                short_indices,
                short_lengths,
            )
            cube_pipe_barrier(PIPE.ALL)
            vec_pipe_barrier(PIPE.ALL)
            global_sync_all()
            onchip_rewind(reset_sync_id=False)

        pre_a = pre_s = None
        if dsl.const_expr(has_mla):
            core = dt.int64(get_block_idx())
            pre_a = Buffer(MemLoc.L1, dt.float8_e4m3fn, make_layout((1024, 32)), data_format="nz")
            pre_s = Buffer(MemLoc.L1, dt.float8_e8m0, make_layout((128, 32)), data_format="nz")
            if is_aic():
                mem_copy(
                    pre_a,
                    tile_slice(wa.reshape(4096, 1024), (1024, 32), (0, core)),
                    options=copy_options(l2_cache_ctl=4),
                )
                scale_tile = (
                    sa.view(dtype=dt.float8_e8m0)
                    .reshape(64, 1024, 2)[0:64, core * 32 : (core + 1) * 32, 0:2]
                    .permute(0, 2, 1)
                    .flatten(0, 1)
                )
                mem_copy(pre_s, scale_tile, options=copy_options(l2_cache_ctl=4))

            mla_query = p_query if dsl.const_expr(is_short) else query
            c_indices = None
            c_lengths = None
            if dsl.const_expr(has_cmp):
                c_indices = (short_indices if dsl.const_expr(is_short) else cmp_idx).view(6, 512)
                c_lengths = (short_lengths if dsl.const_expr(is_short) else cmp_lengths).view(6)
            mla(
                o_gm.view(rows * 8, 512),
                mla_query.view(rows * 8, 512),
                sinks.view(1, 8),
                ori,
                ori_table,
                workspace,
                cmp,
                cmp_table,
                c_indices,
                ori_idx.view(rows, ori_width),
                cu.view(1, 2),
                ori_lengths.view(rows),
                c_lengths,
                metadata,
                attn_scale,
                attn_batch,
                address,
            )
            if is_aiv():
                vec_sync_block_arrive(PIPE.MTE3, MLA_POST_O_FENCE, mode=0)
                vec_sync_block_wait(PIPE.S, MLA_POST_O_FENCE, mode=0)
            cube_sync_all()
            vec_sync_all()
            onchip_rewind(reset_sync_id=False)
            # Rebind in the original allocation order before W4A allocates any L1.
            pre_a = Buffer(MemLoc.L1, dt.float8_e4m3fn, make_layout((1024, 32)), data_format="nz")
            pre_s = Buffer(MemLoc.L1, dt.float8_e8m0, make_layout((128, 32)), data_format="nz")

        w4a(
            o_gm,
            cos_gm,
            sin_gm,
            wa,
            sa,
            wb,
            sb,
            xf,
            xs,
            mid,
            mf,
            ms,
            win,
            rank,
            res,
            pre,
            post,
            comb,
            fn,
            sc,
            bs,
            gamma,
            mhc_scr,
            nres,
            npre,
            npost,
            ncomb,
            ybf,
            yfp8,
            ysf,
            neps,
            heps,
            n1_gw,
            n1_text,
            n1_visual,
            n1_img,
            n1_a,
            n1_sa,
            n1_mult,
            n1_logits,
            n1_ids,
            n1_prob,
            n1_meta,
            n1_xfp4,
            n1_sxfp4,
            n1_gu_s,
            pre_a=pre_a,
            pre_s=pre_s,
        )
        if dsl.const_expr(full):
            onchip_rewind(reset_sync_id=True)
            fp4(
                n1_ids,
                yfp8,
                ysf,
                n1_xfp4,
                n1_sxfp4,
                w13,
                s13,
                gu4,
                q4,
                sf4,
                w2,
                s2,
                part24,
                n1_prob,
                n1_a,
                n1_sa,
                n1_gu_s,
                q_s,
                sf_s,
                z,
                sz,
                shared,
                n1_meta,
                ybf,
                n1_gw,
                n1_logits,
                n1_text,
                n1_visual,
                n1_img,
                n1_mult,
                gated=True,
                fast_gate=spec.fp4_moe.fast_gate and rows == 6,
                pre_gated=True,
                n1_full=True,
                window=win,
                rank_id=rank,
                wave0_push=True,
            )
            if is_aic():
                if dsl.const_expr(spec.w4b_mhc_mode < 0):
                    BlockSync("all_cube_to_vec", flag_id=W4B_DOWN_AIC2VEC).arrive(PIPE.FIXPIPE)
            elif is_aiv():
                if dsl.const_expr(spec.w4b_mhc_mode < 0):
                    BlockSync("all_cube_to_vec", flag_id=W4B_DOWN_AIC2VEC).wait(PIPE.S)
                vec_pipe_barrier(PIPE.MTE3)
                p8_sync = BlockSync("all_vec_to_vec", flag_id=W4B_P8_SYNC)
                p8_sync.arrive(PIPE.MTE3)
                p8_sync.wait(PIPE.S)
            onchip_rewind()
            w4b(
                part24,
                shared,
                moe_out,
                n1_prob,
                n1_mult,
                win,
                rank,
                nres,
                npre,
                npost,
                ncomb,
                fn2,
                sc2,
                bs2,
                gamma2,
                mhc_scr,
                next_res,
                next_pre,
                next_post,
                next_comb,
                next_y,
                next_fp8,
                next_gsf,
                neps2,
                heps2,
                spec.w4b_mhc_mode,
            )

    @host
    def launch(
        o_gm: Tensor,
        cos_gm: Tensor,
        sin_gm: Tensor,
        wa: Tensor,
        sa: Tensor,
        wb: Tensor,
        sb: Tensor,
        xf: Tensor,
        xs: Tensor,
        mid: Tensor,
        mf: Tensor,
        ms: Tensor,
        win: Tensor,
        rank: dt.uint64,
        res: Tensor,
        pre: Tensor,
        post: Tensor,
        comb: Tensor,
        fn: Tensor,
        sc: Tensor,
        bs: Tensor,
        gamma: Tensor,
        mhc_scr: Tensor,
        nres: Tensor,
        npre: Tensor,
        npost: Tensor,
        ncomb: Tensor,
        ybf: Tensor,
        yfp8: Tensor,
        ysf: Tensor,
        neps: dt.float32,
        heps: dt.float32,
        n1_gw: Tensor,
        n1_text: Tensor,
        n1_visual: Tensor,
        n1_img: Tensor,
        n1_a: Tensor,
        n1_sa: Tensor,
        n1_mult: dt.float32,
        n1_logits: Tensor,
        n1_ids: Tensor,
        n1_prob: Tensor,
        n1_meta: Tensor,
        n1_xfp4: Tensor,
        n1_sxfp4: Tensor,
        n1_gu_s: Tensor,
        w13: Tensor,
        s13: Tensor,
        gu4: Tensor,
        q4: Tensor,
        sf4: Tensor,
        w2: Tensor,
        s2: Tensor,
        part24: Tensor,
        q_s: Tensor,
        sf_s: Tensor,
        z: Tensor,
        sz: Tensor,
        shared: Tensor,
        moe_out: Tensor,
        fn2: Tensor,
        sc2: Tensor,
        bs2: Tensor,
        gamma2: Tensor,
        next_res: Tensor,
        next_pre: Tensor,
        next_post: Tensor,
        next_comb: Tensor,
        next_y: Tensor,
        next_fp8: Tensor,
        next_gsf: Tensor,
        neps2: dt.float32,
        heps2: dt.float32,
        query: Tensor,
        ori: Tensor,
        ori_idx: Tensor,
        ori_table: Tensor,
        ori_lengths: Tensor,
        sinks: Tensor,
        cu: Tensor,
        metadata: Tensor,
        workspace: Tensor,
        cmp: Tensor,
        cmp_idx: Tensor,
        cmp_table: Tensor,
        cmp_lengths: Tensor,
        attn_scale: dt.float32,
        attn_batch: dt.int32,
        address: Tensor,
        px: Tensor,
        px_sf: Tensor,
        wqkv: Tensor,
        wqkv_sf: Tensor,
        q_gamma: Tensor,
        kv_gamma: Tensor,
        wqb: Tensor,
        wqb_sf: Tensor,
        p_cos: Tensor,
        p_sin: Tensor,
        p_slots: Tensor,
        p_cache: Tensor,
        p_combined: Tensor,
        p_scale_staging: Tensor,
        p_q_quant: Tensor,
        p_q_scale: Tensor,
        p_q_norm: Tensor,
        p_query: Tensor,
        p_gap: dt.int64,
        p_q_eps: dt.float32,
        p_kv_eps: dt.float32,
        short_positions: Tensor,
        short_cu: Tensor,
        short_used: Tensor,
        short_indices: Tensor,
        short_lengths: Tensor,
    ):
        decode_kernel[32](
            o_gm,
            cos_gm,
            sin_gm,
            wa,
            sa,
            wb,
            sb,
            xf,
            xs,
            mid,
            mf,
            ms,
            win,
            rank,
            res,
            pre,
            post,
            comb,
            fn,
            sc,
            bs,
            gamma,
            mhc_scr,
            nres,
            npre,
            npost,
            ncomb,
            ybf,
            yfp8,
            ysf,
            neps,
            heps,
            n1_gw,
            n1_text,
            n1_visual,
            n1_img,
            n1_a,
            n1_sa,
            n1_mult,
            n1_logits,
            n1_ids,
            n1_prob,
            n1_meta,
            n1_xfp4,
            n1_sxfp4,
            n1_gu_s,
            w13,
            s13,
            gu4,
            q4,
            sf4,
            w2,
            s2,
            part24,
            q_s,
            sf_s,
            z,
            sz,
            shared,
            moe_out,
            fn2,
            sc2,
            bs2,
            gamma2,
            next_res,
            next_pre,
            next_post,
            next_comb,
            next_y,
            next_fp8,
            next_gsf,
            neps2,
            heps2,
            query,
            ori,
            ori_idx,
            ori_table,
            ori_lengths,
            sinks,
            cu,
            metadata,
            workspace,
            cmp,
            cmp_idx,
            cmp_table,
            cmp_lengths,
            attn_scale,
            attn_batch,
            address,
            px,
            px_sf,
            wqkv,
            wqkv_sf,
            q_gamma,
            kv_gamma,
            wqb,
            wqb_sf,
            p_cos,
            p_sin,
            p_slots,
            p_cache,
            p_combined,
            p_scale_staging,
            p_q_quant,
            p_q_scale,
            p_q_norm,
            p_query,
            p_gap,
            p_q_eps,
            p_kv_eps,
            short_positions,
            short_cu,
            short_used,
            short_indices,
            short_lengths,
        )

    return dsl.compile(
        launch,
        *w4a_tensor_specs(spec),
        *_w4b_tensor_specs(spec),
        *mla_specs,
        *projection_specs,
        *short_specs,
    )


def _mhc_weights(inputs: MHCInputs) -> tuple:
    return inputs.projection, inputs.scale, inputs.base, inputs.gamma


def fused_decode_layer(
    spec: FusedLayerSpec,
    ubmem_ctx: "UbMemWindowContext",
    attn_bundle: FusedAttentionBundle,
    mhc_bundle: FusedMHCBundle,
    moe_bundle: FusedMoEBundle | None = None,
    front_bundle: R21FrontBundle | ConsumerShortFrontBundle | None = None,
) -> FusedLayerResult:
    """Launch with preallocated device buffers and return views of written outputs.

    The caller owns all tensor lifetimes for ACLGraph replay. Short C1 replay
    must recheck the scheduler's CPU visibility bound on every dispatch.
    """
    from ..comm import wait_for_ubmem_producer

    if ubmem_ctx.world_size != 8:
        raise ValueError("Fused decode requires eight UbMem peers")
    if (spec.front_end is FrontEndKind.NONE) != (attn_bundle.mla is None):
        raise ValueError("MLA buffers must match the selected front-end stage")
    m = mhc_bundle.inputs
    y = mhc_bundle.outputs
    args = (
        *_tensor_fields(attn_bundle.w4a),
        ubmem_ctx.window,
        ubmem_ctx.rank,
        m.residual,
        m.pre,
        m.post,
        m.comb,
        *_mhc_weights(m),
        mhc_bundle.scratch,
        *_tensor_fields(y),
        m.norm_eps,
        m.hc_eps,
    )
    if (spec.back_end is BackEndKind.W4A_ONLY) != (moe_bundle is None):
        raise ValueError("MoE bindings must match the selected back-end stage")
    if moe_bundle is not None:
        args += _tensor_fields(moe_bundle.head)
    else:
        args += (0.0,)
    expert_output = None
    next_mhc = None
    if spec.back_end is BackEndKind.W4A_N1_FULL:
        if (
            moe_bundle is None
            or moe_bundle.body is None
            or moe_bundle.next_inputs is None
            or moe_bundle.next_outputs is None
        ):
            raise ValueError("N1-Full requires the body and following mHC tensor slots")
        next_m = moe_bundle.next_inputs
        next_y = moe_bundle.next_outputs
        args += (
            *_tensor_fields(moe_bundle.body),
            *_mhc_weights(next_m),
            *_tensor_fields(next_y),
            next_m.norm_eps,
            next_m.hc_eps,
        )
        if spec.w4b_mhc_mode >= 0:
            next_mhc = next_y
        else:
            expert_output = moe_bundle.body.out
    else:
        args += (0.0, 0.0)

    if spec.front_end is FrontEndKind.R21_MLA:
        if not isinstance(front_bundle, R21FrontBundle):
            raise ValueError("R21 projection requires its tensor bindings")
    elif spec.front_end is FrontEndKind.SOURCE_CONSUMER_SHORT:
        if not isinstance(front_bundle, ConsumerShortFrontBundle):
            raise ValueError("Short C1 requires projection and scheduler proof")
    elif front_bundle is not None:
        raise ValueError("This specialization does not consume a projection bundle")

    mla_args = attn_bundle.mla
    if mla_args is not None:
        is_short = isinstance(front_bundle, ConsumerShortFrontBundle)
        if mla_args.cmp_kv is not None and spec.swa_only:
            raise ValueError("SWA specialization cannot receive compressed KV")
        if spec.swa_only and any(
            x is not None for x in (mla_args.cmp_indices, mla_args.cmp_table, mla_args.cmp_lengths)
        ):
            raise ValueError("SWA specialization cannot receive compressed metadata")
        if not spec.swa_only and (mla_args.cmp_kv is None or mla_args.cmp_table is None):
            raise ValueError("Full MLA requires compressed KV and its block table")
        if not is_short and (
            mla_args.query is None
            or (not spec.swa_only and (mla_args.cmp_indices is None or mla_args.cmp_lengths is None))
        ):
            raise ValueError("The selected MLA stage requires materialized Q and compressed indices")
        args += tuple(
            getattr(mla_args, field.name)
            for field in fields(mla_args)
            if getattr(mla_args, field.name) is not None
            and not (is_short and field.name in ("query", "cmp_indices", "cmp_lengths"))
        )
    else:
        args += (0.0, 0)
    if isinstance(front_bundle, R21FrontBundle):
        args += _tensor_fields(front_bundle)
    elif isinstance(front_bundle, ConsumerShortFrontBundle):
        args += (
            *_tensor_fields(front_bundle.projection),
            front_bundle.positions,
            front_bundle.cu,
            front_bundle.used,
            front_bundle.indices,
            front_bundle.lengths,
        )
    else:
        args += (0, 0.0, 0.0)

    import torch

    from .._internal.core_grid import TRACK_F_GRID, stream_grid

    stream_grid(torch.npu.current_stream(), TRACK_F_GRID)
    wait_for_ubmem_producer()
    compile_fused_decode_layer(spec)(*args)
    return FusedLayerResult(attn_bundle.w4a.attention, y, expert_output, next_mhc)
