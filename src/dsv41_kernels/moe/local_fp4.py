# SPDX-License-Identifier: Apache-2.0
"""Ungated local expert program, using the TP8 FP4 body and a local BF16 epilogue."""

import triton
import triton.language as tl

from .._internal.core_grid import TRACK_F_GRID, CoreGrid
from .._internal.programs import device_program
from .._internal.sync_contract import W4B_STANDALONE_C2V, W4B_STANDALONE_P8_SYNC
from .config import FP4MoEConfig
from .fp4_moe import (
    DEDUP_META_I32,
    DN_BIG,
    DN_TILE_BYTES,
    DSPARK_EXPERTS,
    DSPARK_ROUTES,
    DSPARK_TOKENS,
    KP,
    N_UP,
    TARGET_EXPERTS,
    TARGET_ROUTES,
    TARGET_TOKENS,
    H,
    build_fp4_moe_body,
)


@device_program
def compile_local_fp4(config: FP4MoEConfig, *, draft: bool, batched: bool, grid: CoreGrid = TRACK_F_GRID):
    """Submit padded six-row groups as one DSL host call. The stream orders full kernel launches."""
    if config == FP4MoEConfig(pramp_mode=0):
        from .._internal import ascendc

        aot = ascendc.program(f"local_fp4_{'draft' if draft else 'target'}", grid)
        if aot is not None:
            if not batched:
                return lambda *args: aot(*args, 0)

            def _run_batched(*args):
                for group in range(args[0].shape[0]):
                    aot(*args, group)

            return _run_batched
    return _compile_local_fp4_dsl(config, draft=draft, batched=batched, grid=grid)


def _compile_local_fp4_dsl(config: FP4MoEConfig, *, draft: bool, batched: bool, grid: CoreGrid = TRACK_F_GRID, single_launch: bool = False):
    import cannbotdsl as d
    from cannbotdsl import (
        PIPE,
        Buffer,
        MemLoc,
        get_block_idx,
        get_subblock_id,
        host,
        is_aic,
        kernel,
        mem_copy,
        vec_pipe_barrier,
    )
    from cannbotdsl import (
        dtypes as dt,
    )
    from cannbotdsl.lang import vf
    from cannbotdsl.ops import reg
    from cannbotdsl.ops.reg.cast import RoundingMode
    from cannbotdsl.ops.sync import BlockSync, onchip_rewind
    from cannbotdsl.tensor import from_tensor, make_layout

    resident_aic, resident_aiv = grid.num_aic, grid.num_aiv
    slices = config.slices
    tokens, routes, experts = (
        (DSPARK_TOKENS, DSPARK_ROUTES, DSPARK_EXPERTS) if draft else (TARGET_TOKENS, TARGET_ROUTES, TARGET_EXPERTS)
    )
    groups = d.Dim("groups", min=1, max=342) if (batched or single_launch) else 1
    fp4_body = build_fp4_moe_body(config, draft=draft, routed_only=True, grid=grid)
    ts = d.TensorSpec
    base_specs = [
        ts((groups, routes), dt.int64),
        ts((tokens * slices, H // 2), dt.uint8),
        ts((tokens * slices, H // 32), dt.uint8),
        ts((experts * N_UP * H // 2,), dt.uint8),
        ts((experts * N_UP * (H // 32),), dt.uint8),
        ts((routes * tokens * slices, N_UP), dt.bfloat16),
        ts((routes * 16, KP // 2), dt.uint8),
        ts((routes * 16, 32), dt.uint8),
        ts((experts * (H // DN_BIG) * DN_TILE_BYTES,), dt.uint8),
        ts((experts * H * (KP // 32),), dt.uint8),
        ts((4 * tokens, H), dt.bfloat16),
        ts((groups, routes), dt.float32),
        ts((DEDUP_META_I32,), dt.int32),
        ts((groups, tokens, H), dt.bfloat16),
        ts((groups, tokens, H), dt.bfloat16),
    ]

    @d.jit
    def _local_epilogue(part24, out):
        if is_aic():
            BlockSync("all_cube_to_vec", flag_id=W4B_STANDALONE_C2V).arrive(PIPE.FIXPIPE)
        else:
            BlockSync("all_cube_to_vec", flag_id=W4B_STANDALONE_C2V).wait(PIPE.S)
            vec_pipe_barrier(PIPE.MTE3)
            p_sync = BlockSync("all_vec_to_vec", flag_id=W4B_STANDALONE_P8_SYNC)
            p_sync.arrive(PIPE.MTE3)
            p_sync.wait(PIPE.S)
            aiv = dt.int64(get_block_idx()) * 2 + dt.int64(get_subblock_id())
            for job in d.range(aiv, tokens * 10, resident_aiv):
                tok = job // 10
                c512 = job % 10
                col = c512 * 512
                p4_ub = Buffer(MemLoc.UB, dt.bfloat16, make_layout((4, 512)))
                o_ub = Buffer(MemLoc.UB, dt.bfloat16, make_layout((512,)))
                for cp in d.range(4):
                    mem_copy(
                        p4_ub[cp : cp + 1, None], part24[cp * tokens + tok : cp * tokens + tok + 1, col : col + 512]
                    )
                vec_pipe_barrier(PIPE.ALL)
                p4_f = p4_ub.reshape(4 * 512)
                with vf(mode="simd"):
                    m64 = reg.full_mask()
                    for k in d.range(8, unroll=8):
                        off = k * 64
                        acc = reg.vdups(dt.float32(0.0), dtype=dt.float32)
                        for cp in d.range(4, unroll=4):
                            acc = reg.vadd(
                                acc,
                                reg.vcast(
                                    reg.vload_unpack(p4_f, cp * 512 + off, unpack_mode=reg.UnpackMode.B16_TO_B32),
                                    dt.float32,
                                    mask=m64,
                                ),
                                mask=m64,
                            )
                        reg.vstore_pack(
                            o_ub,
                            off,
                            reg.vcast(acc, dt.bfloat16, mask=m64, rounding=RoundingMode.RN),
                            m64,
                            pack_mode=reg.PackMode.B32_TO_B16,
                        )
                    reg.vmem_bar(mode="vst_vld")
                vec_pipe_barrier(PIPE.ALL)
                mem_copy(from_tensor(out, dt.bfloat16, make_layout((512,)), offset=(tok * H + col) * 2), o_ub)
                vec_pipe_barrier(PIPE.MTE3)
        onchip_rewind()

    @kernel(schedmode=1)
    def local_group(
        ids_all,
        x_fp4,
        sx_fp4,
        w13,
        s13,
        gu4,
        q4,
        sf4,
        w2,
        s2,
        part24,
        prob_all,
        meta_gm,
        out_all,
        bf_all,
        multiplier: dt.float32,
        group: dt.int64,
    ):
        # from_tensor offsets are bytes, including int64 IDs and float32 probabilities.
        r = group * routes
        x = group * tokens * H
        ids = from_tensor(ids_all, dt.int64, make_layout((routes,)), offset=r * 8)
        prob = from_tensor(prob_all, dt.float32, make_layout((routes,)), offset=r * 4)
        x_bf = from_tensor(bf_all, dt.bfloat16, make_layout((tokens, H)), offset=x * 2)
        out = from_tensor(out_all, dt.bfloat16, make_layout((tokens, H)), offset=x * 2)
        fp4_body(
            ids,
            None,
            None,
            x_fp4,
            sx_fp4,
            w13,
            s13,
            gu4,
            q4,
            sf4,
            w2,
            s2,
            part24,
            prob,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            meta_gm,
            x_bf,
            None,
            None,
            None,
            None,
            None,
            multiplier,
            gated=False,
        )
        _local_epilogue(part24, out)

    @host
    def run_groups(
        ids: d.Tensor,
        x_fp4: d.Tensor,
        sx_fp4: d.Tensor,
        w13: d.Tensor,
        s13: d.Tensor,
        gu4: d.Tensor,
        q4: d.Tensor,
        sf4: d.Tensor,
        w2: d.Tensor,
        s2: d.Tensor,
        part24: d.Tensor,
        prob: d.Tensor,
        meta_gm: d.Tensor,
        out: d.Tensor,
        x_bf: d.Tensor,
        multiplier: dt.float32,
    ):
        for group in d.range(ids.shape[0]):
            local_group[resident_aic](
                ids,
                x_fp4,
                sx_fp4,
                w13,
                s13,
                gu4,
                q4,
                sf4,
                w2,
                s2,
                part24,
                prob,
                meta_gm,
                out,
                x_bf,
                multiplier,
                group,
            )

    if single_launch:
        @host
        def run_one(
            ids: d.Tensor,
            x_fp4: d.Tensor,
            sx_fp4: d.Tensor,
            w13: d.Tensor,
            s13: d.Tensor,
            gu4: d.Tensor,
            q4: d.Tensor,
            sf4: d.Tensor,
            w2: d.Tensor,
            s2: d.Tensor,
            part24: d.Tensor,
            prob: d.Tensor,
            meta_gm: d.Tensor,
            out: d.Tensor,
            x_bf: d.Tensor,
            multiplier: dt.float32,
            group: dt.int64,
        ):
            local_group[resident_aic](
                ids, x_fp4, sx_fp4, w13, s13, gu4, q4, sf4, w2, s2, part24, prob, meta_gm, out, x_bf, multiplier, group
            )

        return d.compile(run_one, *base_specs, dt.float32, dt.int64)

    return d.compile(run_groups, *base_specs, dt.float32)


@triton.jit
def pad_local_ids(tail, live_routes, DRAFT: tl.constexpr, ROUTES: tl.constexpr):
    # Live routes can touch at most 30 blocks for target and 12 for draft.
    # Choose an unused block, so padding cannot exhaust a live expert's scratch.
    lane = tl.arange(0, 32)
    ids = tl.load(tail + lane, mask=lane < live_routes, other=-1).to(tl.int32)
    block = lane + 1
    occupied = tl.sum(((ids[:, None] >> 3) == block[None, :]).to(tl.int32), axis=0)
    block_limit = 16 if DRAFT else 48
    start = tl.min(tl.where((occupied == 0) & (block < block_limit), block, block_limit), axis=0) * 8
    if DRAFT:
        padding = start + (lane & 7)
    else:
        # Keep the target's live expert order modulo four. For a one-row
        # tail, expert zero can own all six dummy routes if unused.
        has_zero = tl.max((ids == 0).to(tl.int32), axis=0)
        offset = (lane & 3) + ((lane // 6) & 1) * 4
        use_zero = (has_zero == 0) & ((live_routes == 30) | (lane == 0))
        padding = tl.where(use_zero, 0, start + offset)
    tl.store(tail + live_routes + lane, padding.to(tl.int64), mask=lane < ROUTES - live_routes)
