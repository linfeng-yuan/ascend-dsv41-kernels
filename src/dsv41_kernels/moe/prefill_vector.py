# SPDX-License-Identifier: Apache-2.0
"""Vector stages shared numerically with the six-row FP4 path."""

from .._internal.programs import device_program
from .config import FP4MoEConfig
from .fp4_moe import KP, N_UP, H, build_fp4_moe_body
from .prefill_cube import CHUNK_TOKENS, SLICES


@device_program
def compile_prefill_vector(vectors: int, gate: bool):
    """Apply the same BF16 rounding, E8M0 exponents and adaptive 2/3/4-slice quantizer."""
    from .._internal import ascendc
    from .._internal.core_grid import CoreGrid

    if vectors % 2 == 0:
        aot = ascendc.program("prefill_vec_gate" if gate else "prefill_vec_x", CoreGrid(vectors // 2, vectors))
        if aot is not None:
            return aot
    import cannbotdsl as d
    from cannbotdsl import (
        PIPE,
        Buffer,
        Constexpr,
        MemLoc,
        get_block_idx,
        get_ctrl,
        host,
        jit,
        kernel,
        mem_copy,
        scalar,
        set_ctrl,
        vec_pipe_barrier,
    )
    from cannbotdsl import dtypes as dt
    from cannbotdsl.lang import vf
    from cannbotdsl.ops import reg
    from cannbotdsl.tensor import from_tensor, make_layout

    quantize, swiglu, decompose = build_fp4_moe_body(FP4MoEConfig(), routed_only=True, prefill=True)
    ts = d.TensorSpec
    tokens = d.Dim("tokens", min=6, max=CHUNK_TOKENS)
    xrows = d.Dim("xrows", min=24, max=CHUNK_TOKENS * SLICES)
    routes = d.Dim("routes", min=36, max=CHUNK_TOKENS * 6)
    yrows = d.Dim("yrows", min=144, max=CHUNK_TOKENS * 6 * SLICES)

    @kernel(schedmode=1)
    def quant_x(x, q, sf):
        core = dt.int64(get_block_idx())
        saved = get_ctrl()
        set_ctrl(saved & ~((1 << 60) | (1 << 48)))
        for stripe in d.range(core, x.shape[0] * 5, vectors):
            group = stripe // 30
            quantize(
                from_tensor(x, dt.bfloat16, make_layout((6, H)), offset=group * 6 * H * 2),
                from_tensor(q, dt.uint8, make_layout((24, H // 2)), offset=group * 24 * (H // 2)),
                from_tensor(sf, dt.uint8, make_layout((24, H // 32)), offset=group * 24 * (H // 32)),
                stripe=stripe % 30,
            )
            vec_pipe_barrier(PIPE.ALL)
        set_ctrl(saved)

    @host
    def run_x(x: d.Tensor, q: d.Tensor, sf: d.Tensor):
        quant_x[vectors](x, q, sf)

    if not gate:
        return d.compile(
            run_x, ts((tokens, H), dt.bfloat16), ts((xrows, H // 2), dt.uint8), ts((xrows, H // 32), dt.uint8)
        )

    @jit
    def quant_gate_row(src, prob, mult, bf, tmp, tmp32, q, sf, ns: Constexpr[int]):
        with vf(mode="simd"):
            mask = reg.full_mask()
            first = reg.create_mask("vl32", elem_bits=32)
            zero = reg.vdups(dt.float32(0.0), dtype=dt.float32)
            weight = reg.vmuls(reg.vload_broadcast(prob, 0), mult, mask=mask)
            v0 = swiglu(0, src, weight, zero, first, mask)
            v1 = swiglu(1, src, weight, zero, first, mask)
            v2 = swiglu(2, src, weight, zero, first, mask)
            v3 = swiglu(3, src, weight, zero, first, mask)
            v4 = swiglu(4, src, weight, zero, first, mask)
            decompose(v0, v1, v2, v3, v4, bf, tmp, tmp32, q, sf, ns)
            reg.vmem_bar(mode="vst_vld")

    @kernel(schedmode=1)
    def gate_rows(gu, probabilities, counts, q4, sf4, mult: dt.float32):
        core = dt.int64(get_block_idx())
        saved = get_ctrl()
        set_ctrl(saved & ~((1 << 60) | (1 << 48)))
        src = Buffer(MemLoc.UB, dt.bfloat16, make_layout((SLICES + 1, N_UP)))
        prob = Buffer(MemLoc.UB, dt.float32, make_layout((8,)))
        bf = Buffer(MemLoc.UB, dt.bfloat16, make_layout((384,)))
        tmp = Buffer(MemLoc.UB, dt.fp4x2_e2m1, make_layout((512,)))
        tmp32 = from_tensor(tmp, dt.uint32, make_layout((64,)))
        q = Buffer(MemLoc.UB, dt.uint8, make_layout((4, 192)))
        sf = Buffer(MemLoc.UB, dt.uint8, make_layout((4, 32)))
        src_f = src.reshape((SLICES + 1) * N_UP)
        q_f = q.reshape(4 * 192)
        sf_f = sf.reshape(4 * 32)
        for rid in d.range(core, counts.shape[0], vectors):
            row = rid * SLICES
            ns = dt.int64(scalar.load_bypass(counts.ptr(rid)))
            mem_copy(src[:4, None], gu[row : row + 4, None])
            mem_copy(prob[:1], probabilities[rid : rid + 1])
            vec_pipe_barrier(PIPE.ALL)
            if ns == 4:
                quant_gate_row(src_f, prob, mult, bf, tmp, tmp32, q_f, sf_f, 4)
            elif ns == 3:
                quant_gate_row(src_f, prob, mult, bf, tmp, tmp32, q_f, sf_f, 3)
            else:
                quant_gate_row(src_f, prob, mult, bf, tmp, tmp32, q_f, sf_f, 2)
            vec_pipe_barrier(PIPE.ALL)
            for s in d.range_constexpr(4):
                mem_copy(
                    from_tensor(q4, dt.uint8, make_layout((KP // 2,)), offset=(row + s) * (KP // 2)),
                    from_tensor(q, dt.uint8, make_layout((KP // 2,)), offset=s * 192),
                )
            mem_copy(from_tensor(sf4, dt.uint8, make_layout((128,)), offset=row * 32), sf_f)
            vec_pipe_barrier(PIPE.ALL)
        set_ctrl(saved)

    @host
    def run_gate(gu: d.Tensor, prob: d.Tensor, counts: d.Tensor, q: d.Tensor, sf: d.Tensor, mult: dt.float32):
        gate_rows[vectors](gu, prob, counts, q, sf, mult)

    return d.compile(
        run_gate,
        ts((yrows, N_UP), dt.bfloat16),
        ts((routes,), dt.float32),
        ts((routes,), dt.int32),
        ts((yrows, KP // 2), dt.uint8),
        ts((yrows, 32), dt.uint8),
        dt.float32,
    )
