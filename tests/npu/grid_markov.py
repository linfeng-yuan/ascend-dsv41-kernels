"""Compare TP8 Markov IDs, embeddings and all live draft-cache columns with the original 32-AIC DSL."""

import argparse
import importlib.util
import statistics
import sys
import time

import torch
import torch.distributed as dist
from torch_npu import npu

from dsv41_kernels.comm import UbMemWindowContext
from dsv41_kernels.spec_decode import markov


def reference(path):
    spec = importlib.util.spec_from_file_location("dsv41_kernels.spec_decode.original_markov", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def check(ctx, control, original, cores):
    device = npu.current_stream().device
    rng = torch.Generator().manual_seed(42)
    c, v, r, steps = markov.C, markov.V, markov.R, markov.S
    w1 = torch.randn((v, r), generator=rng, dtype=torch.bfloat16).mul_(0.1).to(device)
    w2 = markov.pack_markov_weight(w1, ctx.rank)
    full = torch.randn((steps, v), generator=rng, dtype=torch.bfloat16)
    # Force the first four winners onto the redistributed stripes. Stress the partial final stripe.
    ids = [i * c + (28 + i) * 512 + 7 for i in range(4)] + [v - 1]
    for i, token in enumerate(ids):
        full[i, token] = 64
    full = full.to(device)
    local = full[:, ctx.rank * c : (ctx.rank + 1) * c].contiguous()
    meta = torch.tensor([12, 0, 1065353216, 0, 0, 0, 0, 0], device=device, dtype=torch.int32)
    noise = torch.randn((steps, c), generator=rng).to(device)
    prefix = (torch.zeros(1, dtype=torch.int32, device=device), torch.arange(steps, device=device), meta[:1])
    stream = npu.Stream()
    npu.synchronize()
    for sharded, logits in ((True, local), (False, local), (False, full)):
        gold = None
        for n in [None, *cores]:
            count = n or 32
            if count > npu.get_device_properties(npu.current_device()).cube_core_num:
                raise ValueError("Insufficient device quota")
            npu.set_stream_limit(stream, count, 2 * count)
            try:
                with npu.stream(stream):
                    cache = torch.full((1, steps, v), float("nan"), device=device, dtype=torch.bfloat16)
                    tokens = torch.empty(steps, device=device, dtype=torch.int64)
                    kwargs = dict(
                        draft_logits=cache,
                        temperature=torch.ones(1, device=device),
                        seeds=torch.tensor([42], device=device),
                        sharded=sharded,
                        prepared=(meta, noise),
                    )
                    fn = original.run_tp8_dspark_markov_chain if n is None else markov.run_tp8_dspark_markov_chain

                    def snapshot(embeds, cache=cache, tokens=tokens, sharded=sharded):
                        live = cache[..., ctx.rank * c : (ctx.rank + 1) * c] if sharded else cache
                        return [t.cpu().view(torch.uint8) for t in (tokens, embeds, live)]

                    args = (logits, w1, w2, *prefix, tokens, ctx)
                    observed = snapshot(fn(*args, **kwargs))
                    if gold is None:
                        assert tokens.tolist() == ids, (tokens, ids)
                        gold = observed
                    graph = npu.NPUGraph()
                    with npu.graph(graph, stream=stream):
                        out = fn(*args, **kwargs)
                    tokens.zero_()
                    cache.zero_()
                    samples = []
                    for _ in range(5):
                        stream.synchronize()
                        dist.barrier(group=control)
                        start = time.perf_counter()
                        for _ in range(40):
                            graph.replay()
                        stream.synchronize()
                        samples.append((time.perf_counter() - start) * 25000)
                    errors = torch.tensor(
                        [
                            int((a != b).sum())
                            for result in (observed, snapshot(out))
                            for a, b in zip(result, gold, strict=True)
                        ],
                        dtype=torch.int64,
                    )
                    dist.all_reduce(errors, group=control)
                    graph.reset()
                    if errors.any():
                        raise AssertionError((sharded, logits.shape, n, errors.tolist()))
                    if ctx.rank == 0:
                        print(
                            "Markov",
                            n or "original",
                            sharded,
                            logits.shape[1],
                            "byte_diffs=0 replay_us",
                            round(statistics.median(samples), 2),
                            flush=True,
                        )
            finally:
                npu.reset_stream_limit(stream)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", required=True, help="markov.py from ebcaa04")
    parser.add_argument("--cores", type=int, nargs="+", default=[32, 28])
    options = parser.parse_args()
    npu.set_device(dist.get_node_local_rank())
    npu.config.allow_internal_format = True
    dist.init_process_group("hccl")
    try:
        group = dist.new_group(backend="gloo")
        win = UbMemWindowContext.create(dist.group.WORLD, group, dist.get_rank())
        assert win is not None
        try:
            check(win, group, reference(options.reference), options.cores)
        finally:
            win.close()
    finally:
        dist.destroy_process_group()
