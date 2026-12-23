"""Check installed MIX AOT against an independent 32/64 DSL reference on the same inputs."""

import argparse
import importlib.util
import statistics
import time
from pathlib import Path

import torch
import torch_npu  # noqa: F401

from dsv41_kernels.spec_decode import compile_mix_lmhead


def reference(path):
    spec = importlib.util.spec_from_file_location("dsv41_kernels.spec_decode.gold_mix", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.compile_mix_lmhead


def outputs(x, aux, greedy):
    t = x.shape[0]
    norm = torch.empty_like(x)
    rms = x.new_empty((t * 16 * 8,), dtype=torch.float32)
    out = x.new_empty((t, 16160))
    stats = [x.new_empty((96,), dtype=torch.float32)] if greedy else []
    means = [torch.empty_like(x) for _ in aux]
    return [norm, rms, out, *stats, *aux, *means], [norm, out, *stats, *means]


def bench(fn, args, repeats):
    for _ in range(8):
        fn(*args)
    torch.npu.synchronize()
    samples = []
    for _ in range(5):
        start = time.perf_counter()
        for _ in range(repeats):
            fn(*args)
        torch.npu.synchronize()
        samples.append(1e6 * (time.perf_counter() - start) / repeats)
    return round(statistics.median(samples), 2)


def run(opts):
    torch.npu.set_device(0)
    torch.manual_seed(42)
    gold = reference(opts.reference)
    stream = torch.npu.Stream()
    print("device", torch.npu.get_device_properties(0), flush=True)

    def rand(*shape, dtype=torch.bfloat16):
        return torch.randn(shape, dtype=dtype, device="npu:0")

    weight = rand(16384 * 5120)
    for t, has_aux, greedy in [
        (6, True, True),
        (6, True, False),
        (5, False, False),
        (6, False, True),
        (6, False, False),
    ]:
        x = rand(t, 5120)
        inputs = [
            x,
            rand(t, 4, 5120),
            rand(t, 4, dtype=torch.float32),
            rand(t, 4, 4, dtype=torch.float32),
            rand(t, 4, dtype=torch.float32),
            rand(5120),
            1e-6,
            weight,
        ]
        aux = [rand(t, 4, 5120) for _ in range(3)] if has_aux else []
        ref = gold(t, has_aux=has_aux, greedy=greedy)
        dst, expected = outputs(x, aux, greedy)
        ref(*inputs, *dst)
        torch.npu.synchronize()
        print("gold", t, has_aux, greedy, bench(ref, inputs + dst, opts.repeats), "us", flush=True)
        expected_bits = [v.cpu().view(torch.uint8) for v in expected]
        with torch.npu.stream(stream):
            gold_graph = torch.npu.NPUGraph()
            with torch.npu.graph(gold_graph, stream=stream):
                ref(*inputs, *dst)
            print("gold_replay_us", bench(gold_graph.replay, [], opts.repeats), flush=True)
            gold_graph.reset()
        for n in opts.cores:
            if n > torch.npu.get_device_properties(0).cube_core_num:
                raise ValueError("Requested grid exceeds hardware")
            dst, result = outputs(x, aux, greedy)
            for v in result:
                v.fill_(float("nan"))
            torch.npu.synchronize()
            try:
                torch.npu.set_stream_limit(stream, n, 2 * n)
                with torch.npu.stream(stream):
                    fn = compile_mix_lmhead(t, has_aux=has_aux, greedy=greedy)
                    assert fn.__name__.endswith(f"_aic{n}_v1"), fn
                    print("launch", fn.__name__, torch.npu.get_stream_limit(stream), flush=True)
                    fn(*inputs, *dst)
                    stream.synchronize()
                    diffs = [
                        int((v.cpu().view(torch.uint8) != g).sum()) for v, g in zip(result, expected_bits, strict=True)
                    ]
                    print("byte_diffs(norm,logits,stats?,means...)", diffs, flush=True)
                    assert not any(diffs)
                    print("eager_us", bench(fn, inputs + dst, opts.repeats), flush=True)
                    graph = torch.npu.NPUGraph()
                    with torch.npu.graph(graph, stream=stream):
                        fn(*inputs, *dst)
                    for v in result:
                        v.fill_(float("nan"))
                    graph.replay()
                    stream.synchronize()
                    assert all(
                        torch.equal(v.cpu().view(torch.uint8), g) for v, g in zip(result, expected_bits, strict=True)
                    )
                    print("replay_us", bench(graph.replay, [], opts.repeats), flush=True)
                    graph.reset()
            finally:
                torch.npu.reset_stream_limit(stream)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", required=True, type=Path, help="Original lmhead_mix.py (ebcaa04)")
    parser.add_argument("--cores", type=int, nargs="+", default=[28, 32])
    parser.add_argument("--repeats", type=int, default=100)
    run(parser.parse_args())
