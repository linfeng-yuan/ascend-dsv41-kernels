"""Synthetic TP8 Track F oracle. All ranks must run this test together on a dedicated group."""

import argparse
import ctypes
import statistics
import time
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace as Bundle
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch_npu import npu

from dsv41_kernels import CoreGrid
from dsv41_kernels._internal import ascendc
from dsv41_kernels.attention import allocate_fused_mla_workspace, build_qsmla_n8_metadata
from dsv41_kernels.attention.decode_plan import build_decode_plan
from dsv41_kernels.comm import UbMemWindowContext
from dsv41_kernels.fused_layer import build_fused_group_descriptor, group_compose, launch_fused_decode_group
from dsv41_kernels.moe.fp4_moe import DN_BIG, DN_TILE_BYTES, KP, N_UP

BF, F, I32, U, FP8 = torch.bfloat16, torch.float32, torch.int32, torch.uint8, torch.float8_e4m3fn
H = 5120


def buffers(rows, device, lengths, cu):
    def fill(size, *, dtype, value=0):
        return torch.full((size,), value, device=device, dtype=dtype)

    draft = rows == 5
    if draft:
        plan = build_qsmla_n8_metadata(lengths, lengths, cu_seqlens_q=cu, has_cmp_kv=False, split_kv=False)
    else:
        plan = fill(1024, dtype=I32)
        pos = torch.arange(4090, 4096, dtype=I32, device=device)
        build_decode_plan(plan, pos, lengths.view(-1), fill(1, dtype=I32, value=4096), cu, 1)
    ws, addr = allocate_fused_mla_workspace(plan, num_tokens=rows, swa_only=draft)
    return plan, ws, addr


def fixture(spec, device, *, layers=3):
    """Keep tensor ownership separate from the pointer table, including per-layer page tables and slots."""
    rows = spec.layer_spec.num_tokens
    draft = rows == 5
    experts = 128 if draft else 384
    pages = 32
    torch.manual_seed(42 + dist.get_rank())

    def fill(*shape, dtype=F, value=0):
        return torch.full(shape, value, dtype=dtype, device=device)

    def rand(*shape, dtype=BF):
        return torch.randn(shape, dtype=dtype, device=device) * 0.1

    def packed(*shape):
        return torch.randint(0, 32, shape, dtype=U, device=device)

    def scale(*shape):
        return fill(*shape, dtype=U, value=125)

    def indices(width):
        x = torch.arange(width, dtype=I32, device=device)
        return x.expand(rows, width).contiguous().view(rows, 1, width)

    def mix():
        return Bundle(
            residual=rand(rows, 4, H),
            pre=fill(rows, 4, value=0.25),
            post=fill(rows, 4, value=0.25),
            comb=torch.eye(4, device=device).expand(rows, 4, 4).contiguous(),
            projection=rand(24, 4 * H, dtype=F) * 0.1,
            scale=fill(3, value=0.1),
            base=fill(24),
            gamma=fill(H, dtype=BF, value=1),
            norm_eps=1e-6,
            hc_eps=1e-6,
        )

    cos, sin = rand(rows, 64, dtype=F), rand(rows, 64, dtype=F)
    cu = torch.tensor([0, rows], dtype=I32, device=device)
    lengths = fill(rows, 1, dtype=I32, value=128)
    table = torch.arange(pages, dtype=I32, device=device).unsqueeze(0)
    plan, ws, addr = buffers(rows, device, lengths, cu)
    entries = []
    for _ in range(layers):
        mla = Bundle(
            query=rand(rows, 8, 512),
            ori_kv=packed(pages, 128, 1, 544),
            ori_table=table.clone(),
            ori_indices=indices(256 if draft else 128),
            ori_lengths=lengths,
            sinks=fill(8),
            cu=cu,
            metadata=plan,
            workspace=ws,
            address_workspace=addr,
            scale=0.044194,
            batch_consistency=int(draft),
            cmp_kv=packed(pages, 128, 1, 320),
            cmp_indices=indices(512),
            cmp_table=table,
            cmp_lengths=fill(rows, 1, dtype=I32, value=512),
        )
        front = Bundle(
            activation=rand(rows, H).to(FP8),
            activation_scale=scale(80 * spec.layer_spec.projection_stride * 2),
            qkv_weight=packed(1792 * H),
            qkv_scale=scale(32, 112, 80),
            q_gamma=fill(1280, dtype=BF, value=1),
            kv_gamma=fill(512, dtype=BF, value=1),
            qb_weight=packed(4096 * 1280),
            qb_scale=scale(4096, 40),
            cosine=cos,
            sine=sin,
            slots=torch.arange(rows, dtype=torch.int64, device=device),
            cache=mla.ori_kv.view(-1, 32),
            combined=fill(2, rows, 1792),
            scale_staging=fill(rows, 64, dtype=U),
            quantized_q=fill(rows, 1280, dtype=U).view(FP8),
            q_scale=fill(rows, 40, dtype=U),
            normalized_q=fill(rows, 1280, dtype=BF),
            query=fill(rows, 4096, dtype=BF),
            gap_units=0,
            q_eps=1e-6,
            kv_eps=1e-6,
        )
        w4a = Bundle(
            attention=fill(rows, 8, 512, dtype=BF),
            cosine=cos,
            sine=sin,
            rope_quant=fill(16, 4096, dtype=U).view(FP8),
            rope_scale=fill(16, 128, dtype=U),
            scale_staging=fill(rows, 1024, dtype=BF),
            woa_quant=fill(16, 1024, dtype=U).view(FP8),
            woa_quant_scale=fill(16, 32, dtype=U),
            woa=packed(4096, 1024),
            woa_scale=scale(64, 1024, 2),
            wob=packed(1024, H),
            wob_scale=scale(16, H, 2),
        )
        moe = Bundle(
            gate=rand(experts, H),
            text_bias=fill(experts),
            visual_bias=fill(experts),
            image_mask=fill(rows, dtype=U),
            multiplier=1.0,
            shared_up=packed(N_UP * H),
            shared_up_scale=scale(N_UP * (H // 32)),
            shared_down=packed(H * KP),
            shared_down_scale=scale(H * (KP // 32)),
            w13=packed(experts * N_UP * H // 2),
            s13=scale(experts * N_UP * (H // 32)),
            w2=packed(experts * (H // DN_BIG) * DN_TILE_BYTES),
            s2=scale(experts * H * (KP // 32)),
        )
        entries.append((w4a, mla, mix(), mix(), moe, front))
    return entries


@contextmanager
def limited_stream(n):
    prop = npu.get_device_properties(npu.current_device())
    if n > prop.cube_core_num or 2 * n > prop.vector_core_num:
        raise ValueError(f"Requested {n}/{2 * n} exceeds device capacity")
    stream = npu.Stream()
    torch.npu.set_stream_limit(stream, n, 2 * n)
    try:
        with npu.stream(stream):
            quota = torch.npu.get_stream_limit(stream)
            assert (quota["cube_core_num"], quota["vector_core_num"]) == (n, 2 * n), quota
            yield stream
    finally:
        npu.reset_stream_limit(stream)


def run_case(spec, name, ctx, control, options, reference):
    device = npu.current_stream().device
    entries = fixture(spec, device, layers=options.layers)
    desc = build_fused_group_descriptor(entries, device)
    w4a, mla, mhc, _, moe, front = entries[0]
    x = torch.empty((spec.layer_spec.num_tokens, H), dtype=BF, device=device)
    kv = [entry[1].ori_kv for entry in entries]
    mutable = [mhc.pre, mhc.post, mhc.comb, front.activation, front.activation_scale, *kv]
    initial = [v.clone() for v in mutable]
    npu.synchronize()

    def launch():
        return launch_fused_decode_group(spec, desc, len(entries), ctx, w4a, mla, mhc, (1e-6, 1e-6), moe, front, x)

    intermediates = []

    def snapshot(result):
        state, other, ping, _, *tail = result
        outputs = [state.residual, state.pre, state.post, state.comb, other, *kv, w4a.attention]
        # A boundary layer consumes its predecessor directly through out_res.
        # Include only the ping/pong buffers written by this particular chain.
        if len(entries) > 1:
            outputs.extend(tail)
        if len(entries) > 1 or not spec.head_mla_only:
            outputs.extend([front.query, front.combined])
        if len(entries) > 1 + int(spec.tail_boundary_moe):
            outputs.append(ping)
        if not spec.tail_boundary_moe:
            outputs.extend([state.hidden, state.fp8, state.fp8_scale])
            if len(entries) > 2:
                outputs.append(result[3])
        return [t.view(U).cpu() for t in (*outputs, *intermediates)]

    def restore():
        for t, v in zip(mutable, initial, strict=True):
            t.copy_(v)
        npu.synchronize()

    if options.interleave:
        if reference is None or options.samples % 2:
            raise ValueError("Supply a baseline 24-unit library and an even number of paired rounds")
        gold = {}
        for n in options.grids:
            with limited_stream(n) as stream:
                mla.metadata, mla.workspace, mla.address_workspace = buffers(
                    spec.layer_spec.num_tokens, device, mla.ori_lengths, mla.cu
                )
                with patch.object(ascendc, "_library", return_value=reference):
                    base = ascendc.program.__wrapped__(name, CoreGrid(n, 2 * n))
                candidate = group_compose.compile_fused_decode_group(spec)
                symbol = f"dsv41_{name}_aic{n}_v1"
                assert base.__name__ == candidate.__name__ == symbol
                assert reference._handle != ascendc._library()._handle
                if ctx.rank == 0:
                    print(name, n, torch.npu.get_stream_limit(stream), "capture", flush=True)
                captures = []
                timings = [[], []]

                def verify(stage, outputs, idx, n=n):
                    values = snapshot(outputs)
                    if stage not in gold:
                        gold[stage] = values
                    errors = torch.tensor(
                        [int((v != g).sum()) for v, g in zip(values, gold[stage], strict=True)], dtype=torch.int64
                    )
                    dist.all_reduce(errors, group=control)
                    if errors.any():
                        raise AssertionError((name, n, idx, stage, "byte differences", errors.tolist()))

                for idx, fn in enumerate([base, candidate]):

                    def bind(*args, fn=fn):
                        intermediates[:] = [args[26], args[27], args[28][:1], args[35], args[38]]
                        return fn(*args)

                    with patch.object(group_compose, "compile_fused_decode_group", return_value=bind):
                        restore()
                        dist.barrier(group=control)
                        verify("first", launch(), idx)
                        assert torch.isfinite(gold["first"][0].view(BF)).all() and gold["first"][0].any()
                        assert 0 < int(intermediates[2].cpu().item()) <= intermediates[0].numel()
                        restore()
                        graph = npu.NPUGraph()
                        with npu.graph(graph, stream=stream):
                            captured = launch()
                    captures.append((graph, captured, list(intermediates)))
                    restore()
                    graph.replay()
                    verify("first", captured, idx)
                    restore()
                    for _ in range(10):
                        graph.replay()
                    verify("warm", captured, idx)
                # Every two rounds form ABBA. Both graphs replay on the same
                # stream with restored KV pages, activations and boundary inputs.
                for k in range(options.samples):
                    for idx in (0, 1) if k % 2 == 0 else (1, 0):
                        graph, captured, held = captures[idx]
                        intermediates[:] = held
                        restore()
                        dist.barrier(group=control)
                        t0 = time.perf_counter()
                        for _ in range(options.replays):
                            graph.replay()
                        stream.synchronize()
                        elapsed = torch.tensor((time.perf_counter() - t0) * 1e6 / options.replays, dtype=torch.float64)
                        dist.all_reduce(elapsed, op=dist.ReduceOp.MAX, group=control)
                        timings[idx].append(elapsed.item())
                        verify("repeated", captured, idx)
                for graph, _, _ in captures:
                    graph.reset()
                if ctx.rank == 0:
                    a, b = map(statistics.median, timings)
                    delta = [x - y for x, y in zip(*timings, strict=True)]
                    print(
                        name,
                        n,
                        "TP8 byte_diffs=0 ABBA",
                        "base_us",
                        round(a, 3),
                        "opt_us",
                        round(b, 3),
                        "saved_us",
                        round(a - b, 3),
                        "paired_median_us",
                        round(statistics.median(delta), 3),
                        "wins",
                        sum(d > 0 for d in delta),
                        "of",
                        len(delta),
                        flush=True,
                    )
                    print("rank_max_us", name, n, [[round(x, 3) for x in series] for series in timings], flush=True)
        return

    if reference is None:
        programs = [("DSL32", 32, group_compose._compile_group_dsl(spec))]
    else:
        with patch.object(ascendc, "_library", return_value=reference):
            original = ascendc.program.__wrapped__(name, CoreGrid(32, 64))
        programs = [("R1", 32, original)]
    programs.extend((f"AOT{n}", n, None) for n in options.grids)
    if options.compare_prefetch and name == "track_f_head":
        programs.append(("DSL5", 32, group_compose._compile_group_dsl(replace(spec, qkv_preload_chunks=5))))
    gold = {}
    for label, n, program in programs:
        with limited_stream(n) as stream:
            mla.metadata, mla.workspace, mla.address_workspace = buffers(
                spec.layer_spec.num_tokens, device, mla.ori_lengths, mla.cu
            )
            if program is None:
                fn = group_compose.compile_fused_decode_group(spec)
                assert fn.__name__ == f"dsv41_{name}_aic{n}_v1"
            else:
                fn = program

            def inspect(*args, fn=fn):
                # Preserve the live ID, probability, expert-count, down partial
                # and shared projection tensors at the last layer boundary.
                intermediates[:] = [args[26], args[27], args[28][:1], args[35], args[38]]
                return fn(*args)

            binding = patch.object(group_compose, "compile_fused_decode_group", return_value=inspect)
            if ctx.rank == 0:
                print(name, label, "start", n, 2 * n, "layers", len(entries), flush=True)

            def compare(stage, outputs, label=label):
                values = snapshot(outputs)
                if stage not in gold:
                    gold[stage] = values
                diffs = torch.tensor(
                    [int((v != g).sum()) for v, g in zip(values, gold[stage], strict=True)], dtype=torch.int64
                )
                dist.all_reduce(diffs, group=control)
                if diffs.any():
                    raise AssertionError((name, label, stage, "byte differences", diffs.tolist()))

            with binding:
                restore()
                dist.barrier(group=control)
                compare("first", launch())
                assert 0 < int(intermediates[2].cpu().item()) <= intermediates[0].numel()
                assert torch.isfinite(gold["first"][0].view(BF)).all() and gold["first"][0].any()
                restore()
                graph = npu.NPUGraph()
                with npu.graph(graph, stream=stream):
                    captured = launch()
            restore()
            graph.replay()
            compare("first", captured)
            timings = []
            for _ in range(options.samples):
                restore()
                dist.barrier(group=control)
                start = time.perf_counter()
                for _ in range(options.replays):
                    graph.replay()
                stream.synchronize()
                elapsed = torch.tensor((time.perf_counter() - start) * 1e6 / options.replays, dtype=torch.float64)
                dist.all_reduce(elapsed, op=dist.ReduceOp.MAX, group=control)
                timings.append(elapsed.item())
                compare("repeated", captured)
            graph.reset()
            if ctx.rank == 0:
                print(
                    name,
                    label,
                    "TP8 byte_diffs=0 replay_us",
                    round(statistics.median(timings), 2),
                    "max_rank_samples",
                    [round(v, 2) for v in timings],
                    flush=True,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--compare-prefetch", action="store_true")
    parser.add_argument(
        "--interleave", action="store_true", help="ABBA comparison with --gold-library on every requested grid"
    )
    parser.add_argument("--gold-library", help="Frozen Round 1 AOT library for independent 32/64 comparisons")
    parser.add_argument("--grids", type=int, nargs="+", choices=[28, 32, 36], default=[32, 28])
    parser.add_argument("--layers", type=int, choices=[1, 2, 3], default=3)
    parser.add_argument("--case", choices=["head", "tail", "draft"])
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--replays", type=int, default=40)
    options = parser.parse_args()
    if min(options.samples, options.replays) <= 0:
        parser.error("samples and replays must be positive")
    npu.set_device(dist.get_node_local_rank())
    dist.init_process_group("hccl")
    try:
        group = dist.new_group(backend="gloo")
        win = UbMemWindowContext.create(dist.group.WORLD, group, dist.get_rank())
        assert win is not None
        try:
            reference = ctypes.CDLL(options.gold_library) if options.gold_library else None
            for spec, name in group_compose.track_f_variants().items():
                if not options.case or name == "track_f_" + options.case:
                    run_case(spec, name, win, group, options, reference)
        finally:
            win.close()
    finally:
        dist.destroy_process_group()
