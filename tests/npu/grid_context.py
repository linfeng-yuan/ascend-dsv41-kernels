"""Check all draft KV projection routes against the original 32 x 48 stripe layout on TP8."""

import argparse
import statistics
import time

import torch
import torch.distributed as dist
from torch_npu import npu

from dsv41_kernels.comm import UbMemWindowContext
from dsv41_kernels.moe.mxfp8_linear import run_mxfp8_odd_k_linear
from dsv41_kernels.spec_decode.draft_context import pack_draft_fc, run_draft_context_fused


def run(ctx, control, cores):
    torch.manual_seed(219 + ctx.rank)
    device = npu.current_stream().device

    def weight(rows, width):
        data = torch.randint(0, 64, (rows, width), dtype=torch.uint8).to(device).view(torch.float8_e4m3fn)
        scale = torch.full((rows, width // 64, 2), 123, dtype=torch.uint8, device=device)
        return data, scale

    data, scale = weight(1536, 5120)
    fc, fc_scale = weight(640, 15360)
    wide = torch.randn(6, 15360, dtype=torch.bfloat16).to(device)
    x = wide[:, :5120].contiguous()
    gamma = torch.randn(5120, dtype=torch.bfloat16).to(device)
    norm, kv = torch.empty_like(x), torch.empty((6, 1536), dtype=x.dtype, device=device)
    fused = dict(fc_packed=pack_draft_fc(fc), fc_scales=fc_scale, ubmem_ctx=ctx)

    def launch(mode):
        if mode == "linear":
            return run_mxfp8_odd_k_linear(x, data, scale)
        run_draft_context_fused(
            wide if mode == "fc" else x, gamma, data, scale, norm, kv, **(fused if mode == "fc" else {})
        )
        return norm, kv

    def snapshot(values):
        return [v.view(torch.uint8).cpu() for v in values]

    npu.synchronize()
    stream = npu.Stream()
    golden = {}
    for n in cores:
        if n > npu.get_device_properties(npu.current_device()).cube_core_num:
            raise ValueError("Quota exceeds device")
        npu.set_stream_limit(stream, n, 2 * n)
        try:
            with npu.stream(stream):
                for mode in ("linear", "local", "fc"):
                    kv.fill_(float("nan"))
                    norm.fill_(float("nan"))
                    observed = snapshot(launch(mode))
                    ref = golden.setdefault(mode, observed)
                    assert torch.isfinite(observed[-1].view(torch.bfloat16)).all() and observed[-1].any()
                    graph = npu.NPUGraph()
                    with npu.graph(graph, stream=stream):
                        out = launch(mode)
                    for v in out:
                        v.view(torch.uint8).zero_()
                    graph.replay()
                    replay = snapshot(out)
                    diffs = torch.tensor(
                        [int((a != b).sum()) for r in (observed, replay) for a, b in zip(r, ref, strict=True)]
                    )
                    dist.all_reduce(diffs, group=control)
                    if diffs.any():
                        raise AssertionError((mode, n, diffs.tolist()))
                    samples = []
                    for _ in range(5):
                        stream.synchronize()
                        dist.barrier(group=control)
                        start = time.perf_counter()
                        for _ in range(50):
                            graph.replay()
                        stream.synchronize()
                        samples.append((time.perf_counter() - start) * 20000)
                    graph.reset()
                    if ctx.rank == 0:
                        print(
                            "Context",
                            mode,
                            n,
                            "byte_diffs=0 replay_us",
                            round(statistics.median(samples), 2),
                            flush=True,
                        )
        finally:
            npu.reset_stream_limit(stream)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cores", type=int, nargs="+", default=[32, 28])
    args = parser.parse_args()
    npu.set_device(dist.get_node_local_rank())
    dist.init_process_group("hccl")
    try:
        group = dist.new_group(backend="gloo")
        win = UbMemWindowContext.create(dist.group.WORLD, group, dist.get_rank())
        assert win is not None
        try:
            run(win, group, args.cores)
        finally:
            win.close()
    finally:
        dist.destroy_process_group()
