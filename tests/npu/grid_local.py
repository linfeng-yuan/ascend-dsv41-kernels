"""Compare the non-MIX projection and Engram HC gate against the 32/64 schedule."""

import argparse
import statistics
import time

import torch
from torch_npu import npu

from dsv41_kernels import CoreGrid
from dsv41_kernels.fused_layer.hc_pre_norm import GEMM_SF_BYTES, SCRATCH_FLOATS, compile_gate_hc
from dsv41_kernels.spec_decode.lmhead import _compile
from dsv41_kernels.spec_decode.lmhead_greedy import compile_greedy


def compare(name, build, args, outputs, cores):
    reference = None
    stream = npu.Stream()
    npu.synchronize()
    for n in cores:
        if n > npu.get_device_properties(npu.current_device()).cube_core_num:
            raise ValueError("Requested quota exceeds device")
        npu.set_stream_limit(stream, n, 2 * n)
        try:
            with npu.stream(stream):
                fn = build(CoreGrid(n, 2 * n))
                for value in outputs:
                    value.view(torch.uint8).fill_(0xFF if reference is None else 0xA5)
                fn(*args)
                stream.synchronize()
                observed = [v.cpu().view(torch.uint8) for v in outputs]
                if reference is None:
                    reference = observed
                assert all(torch.equal(a, b) for a, b in zip(reference, observed, strict=True)), (name, n, "eager")
                graph = npu.NPUGraph()
                with npu.graph(graph, stream=stream):
                    fn(*args)
                for value in outputs:
                    value.view(torch.uint8).zero_()
                samples = []
                stream.synchronize()
                for _ in range(5):
                    start = time.perf_counter()
                    for _ in range(100):
                        graph.replay()
                    stream.synchronize()
                    samples.append((time.perf_counter() - start) * 1e4)
                for i, (gold, value) in enumerate(zip(reference, outputs, strict=True)):
                    assert torch.equal(gold, value.cpu().view(torch.uint8)), (name, n, "replay", i)
                print(name, n, "bit-exact replay_us", round(statistics.median(samples), 2), flush=True)
                graph.reset()
        finally:
            npu.reset_stream_limit(stream)


def run(cores):
    npu.set_device(0)
    torch.manual_seed(42)
    f, bf, u = torch.float32, torch.bfloat16, torch.uint8

    def rand(*shape, dtype=bf):
        return torch.randn(shape, dtype=dtype, device="npu:0")

    def zeros(*shape, dtype=f):
        return torch.zeros(shape, dtype=dtype, device="npu:0")

    weight = rand(16384 * 5120)
    for t in (5, 6):
        logits = zeros(t, 16160, dtype=bf)
        operands = [rand(t, 5120), weight, logits]
        compare(f"LMHead{t}", lambda grid, t=t: _compile(t, grid), operands, [logits], cores)
        if t == 6:
            pairs = zeros(96)
            compare("greedy", compile_greedy, [*operands, pairs], [logits, pairs], cores)
    result = zeros(6, 4, 5120, dtype=bf)
    scales = zeros(GEMM_SF_BYTES, dtype=u)
    outputs = [
        zeros(6, 4),
        zeros(6, 4),
        zeros(6, 4, 4),
        zeros(6, 5120, dtype=bf),
        zeros(6, 5120, dtype=u).view(torch.float8_e4m3fn),
    ]
    args = [
        rand(6, 4, 5120),
        rand(6, 4, dtype=f),
        rand(24, 20480, dtype=f),
        rand(3, dtype=f),
        rand(24, dtype=f),
        rand(5120),
        zeros(SCRATCH_FLOATS),
        *outputs,
        scales,
        rand(6, 25600),
        rand(4, 5120),
        rand(4, 5120),
        torch.tensor([0, 1, 1, 0, 1, 1], device="npu:0", dtype=u),
        result,
        rand(6, 5120),
        rand(6, 4, dtype=f),
        rand(6, 4, 4, dtype=f),
        1e-6,
        1e-6,
        1e-6,
    ]
    # Exactly six rows of each 32-row column contain live GEMM scale bytes.
    scales_live = scales.view(80, 32, 2)[:, :6, :]
    for post in (True, False):
        compare(
            f"gate post={post}", lambda g, p=post: compile_gate_hc(p, g), args, [*outputs, scales_live, result], cores
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cores", type=int, nargs="+", default=[32, 28])
    run(parser.parse_args().cores)
