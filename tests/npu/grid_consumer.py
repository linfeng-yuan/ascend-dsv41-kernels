"""Check ordered C1 and C2 score and TopK outputs with more logical tiles than Cube workers."""

import argparse
import statistics
import time

import torch
from torch_npu import npu

from dsv41_kernels.attention.source_consumer import run_source_consumer


def check(cores, ratio):
    device = npu.current_stream().device
    rows, size = 6, 1920
    torch.manual_seed(2026)
    q = torch.randint(0, 128, (rows * 32, 64), dtype=torch.uint8).to(device)
    sf = torch.full((rows * 32, 4), 124, dtype=torch.uint8, device=device)
    w = torch.rand((rows, 32), device=device)
    pages = torch.randint(0, 128, (64, 8704), dtype=torch.uint8).to(device)
    key = pages[:, : 8192 // ratio]
    scales = pages[:, 8192 : 8192 + 512 // ratio]
    scales.fill_(124)
    table = torch.arange(64, dtype=torch.int32, device=device).view(1, -1)
    pos = torch.arange(size * ratio - 6, size * ratio, device=device)
    cu = torch.tensor([0, 6], device=device, dtype=torch.int32)
    used = torch.tensor([size], device=device, dtype=torch.int32)
    cand = torch.arange(2048, dtype=torch.int32, device=device).repeat(rows, 1)
    counts = torch.full((rows, 1) if ratio == 1 else (1,), size if ratio == 1 else 0, device=device, dtype=torch.int32)
    scores = torch.empty((rows, 32768), dtype=torch.uint16, device=device)
    out = torch.empty((rows, 512), dtype=torch.int32, device=device)
    lengths = torch.empty(rows, dtype=torch.int32, device=device)

    def launch():
        run_source_consumer(
            q, sf, w, key, scales, table, pos, cu, used, cand, counts, scores, out, lengths, ratio=ratio
        )

    def snapshot():
        return [t.view(torch.uint8).cpu() for t in (scores[:, :size], out, lengths)]

    ref = None
    stream = npu.Stream()
    npu.synchronize()
    for n in cores:
        if n > npu.get_device_properties(0).cube_core_num:
            raise ValueError("Quota exceeds device")
        npu.set_stream_limit(stream, n, 2 * n)
        try:
            with npu.stream(stream):
                for t in (scores, out, lengths):
                    t.view(torch.uint8).fill_(n)
                launch()
                stream.synchronize()
                assert (lengths.cpu() == 512).all() and (out.cpu() >= 0).all() and (out.cpu() < size).all()
                obs = snapshot()
                if ref is None:
                    ref = obs
                assert all(torch.equal(a, b) for a, b in zip(obs, ref, strict=True)), (ratio, n, "eager")
                graph = npu.NPUGraph()
                with npu.graph(graph, stream=stream):
                    launch()
                times = []
                for _ in range(5):
                    for t in (scores, out, lengths):
                        t.view(torch.uint8).zero_()
                    stream.synchronize()
                    before = time.perf_counter()
                    for _ in range(100):
                        graph.replay()
                    stream.synchronize()
                    times.append((time.perf_counter() - before) * 1e4)
                    assert all(torch.equal(a, b) for a, b in zip(snapshot(), ref, strict=True)), (ratio, n, "graph")
                graph.reset()
                print("Consumer", ratio, n, "byte_diffs=0 replay_us", round(statistics.median(times), 2), flush=True)
        finally:
            npu.reset_stream_limit(stream)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cores", type=int, nargs="+", default=[32, 28])
    args = parser.parse_args()
    npu.set_device(0)
    for ratio in (1, 2):
        check(args.cores, ratio)
