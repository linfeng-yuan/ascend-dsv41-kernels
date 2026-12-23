"""Run with torchrun --nproc-per-node=8 on an isolated TP8 group."""

import argparse
import statistics
import time

import torch
import torch.distributed as dist
from torch_npu import npu

from dsv41_kernels.comm import UbMemWindowContext
from dsv41_kernels.spec_decode.step_staging import DraftStage
from dsv41_kernels.spec_decode.verify import run_tp8_verify_and_sample


def verify_snapshot(ctx, tagged):
    """Run a counted decode step with a hole in the draft table and check all staging writes."""
    device = npu.current_stream().device
    i, i64, f, bf = torch.int32, torch.int64, torch.float32, torch.bfloat16

    def zeros(*shape, dtype=i):
        return torch.zeros(shape, dtype=dtype, device=device)

    def data(values, dtype=i):
        return torch.tensor(values, dtype=dtype, device=device)

    rng = torch.Generator().manual_seed(101)
    logits = torch.randn((6, 129280), generator=rng, dtype=bf)
    local = logits[:, ctx.rank * 16160 : (ctx.rank + 1) * 16160].contiguous().to(device)
    # Equal distributions force acceptance, with the bonus decided across all ranks.
    cache = logits[:5].unsqueeze(0).to(device)
    stage = DraftStage(
        computed=zeros(4),
        last=zeros(4, dtype=i64),
        bins=zeros(4, 129280),
        history=zeros(4, 32768),
        total=zeros(4),
        next_prefill=zeros(4),
        temperature=data([1, 0, 0, 0], f),
        block_table=data([[2] * 256] * 4),
        aux=tuple(torch.randn((6, 5120), generator=rng, dtype=bf).to(device) for _ in range(3)),
        query_ids=zeros(5),
        query_pos=zeros(5, dtype=i64),
        query_start=zeros(5),
        query_lens=zeros(4),
        query_slots=zeros(2048),
        query_padding=zeros(2048, dtype=torch.bool),
        context_pos=zeros(6, dtype=i64),
        context_slots=zeros(6),
        sample_idx=zeros(20, dtype=i64),
        sample_pos=zeros(20, dtype=i64),
        sample_req=zeros(20, dtype=i64),
        out_temp=zeros(4, dtype=f),
        out_seeds=zeros(4, dtype=i64),
        staging=zeros(6, 15360, dtype=bf),
        mask_id=128000,
        page_size=128,
        block_stride=128,
        max_len=32768,
    )
    args = (
        local,
        zeros(1, dtype=i64),
        data([9, 17, 27, 37, 47, 57]),
        data(range(100, 106), i64),
        data(range(6), i64),
        data(range(6)),
        zeros(4),
        data([106]),
    )
    opts = dict(
        ubmem_ctx=ctx,
        tagged=tagged,
        cache=cache,
        seeds=data([42, 43, 44, 45], i64),
        table=data([[17, 27, -1, 47, 57]], i64),
        cu=data([0, 6]),
        stage=stage,
    )
    result = run_tp8_verify_and_sample(*args, **opts)
    npu.current_stream().synchronize()
    counts = [int(t.item()) for t in (result.num_sampled, result.num_rejected, result.num_drafted, result.num_verified)]
    if counts != [6, 0, 4, 4] or stage.out_seeds[0].item() != 42 or stage.query_ids[-1].item() != stage.mask_id:
        raise AssertionError(f"Verify owners failed on rank {ctx.rank}, counts {counts}")
    graph = npu.NPUGraph()
    with npu.graph(graph, stream=npu.current_stream()):
        result = run_tp8_verify_and_sample(*args, **opts)
    start = time.perf_counter()
    for _ in range(20):
        graph.replay()
    npu.current_stream().synchronize()
    if ctx.rank == 0:
        print(
            "Verify",
            ctx._gather_blocks,
            "tagged",
            tagged,
            "replay_us",
            round((time.perf_counter() - start) * 5e4, 2),
            flush=True,
        )
    outputs = [
        result.sampled_token_ids,
        result.num_sampled,
        result.num_rejected,
        result.num_drafted,
        result.num_verified,
        *stage._operands(local),
    ]
    snapshot = [t.cpu().view(torch.uint8) for t in outputs]
    graph.reset()
    return snapshot


def check_grid(grid, cpu_group, reference):
    stream = npu.Stream()
    if grid > npu.get_device_properties(npu.current_device()).cube_core_num:
        raise ValueError("Stream limit exceeds hardware")
    npu.set_stream_limit(stream, grid, 2 * grid)
    try:
        with npu.stream(stream):
            ctx = UbMemWindowContext.create(dist.group.WORLD, cpu_group, dist.get_rank())
            if ctx is None:
                raise RuntimeError("Failed TP8 residency or protocol agreement")
            try:
                assert ctx._gather_blocks == 2 * grid
                failed = 0
                for rows, cols in ((6, 640), (6, 3200), (6, 16160), (5, 16160)):
                    # Give every stripe different bits. Preserve even signed zeros and BF16 NaN payloads.
                    bits = torch.arange(rows * cols, dtype=torch.int32).view(rows, cols)
                    parts = [(bits + 157 * r).to(torch.int16) for r in range(8)]
                    x = parts[ctx.rank].to(stream.device).view(torch.bfloat16)
                    gold = torch.cat(parts, dim=1)
                    y = ctx.all_gather_last_dim_2d(x)
                    stream.synchronize()
                    failed += int((y.view(torch.int16).cpu() != gold).sum())
                    graph = npu.NPUGraph()
                    with npu.graph(graph, stream=stream):
                        y = ctx.all_gather_last_dim_2d(x)
                    samples = []
                    for _ in range(5):
                        start = time.perf_counter()
                        for _ in range(20):
                            graph.replay()
                        stream.synchronize()
                        samples.append((time.perf_counter() - start) * 5e4)
                    failed += int((y.view(torch.int16).cpu() != gold).sum())
                    graph.reset()
                    if ctx.rank == 0:
                        print(
                            "AllGather", grid, rows, cols, "replay_us", round(statistics.median(samples), 2), flush=True
                        )
                for tagged in (True, False):
                    snapshot = verify_snapshot(ctx, tagged)
                    gold = reference.setdefault(tagged, snapshot)
                    failed += sum(int((v != g).sum()) for v, g in zip(snapshot, gold, strict=True))
                total = torch.tensor([failed], dtype=torch.int64)
                dist.all_reduce(total, group=cpu_group)
                if total.item():
                    raise AssertionError(f"{total.item()} mismatches across TP8")
                if ctx.rank == 0:
                    print("TP8 bit-exact", grid, flush=True)
            finally:
                ctx.close()
    finally:
        npu.reset_stream_limit(stream)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cores", type=int, nargs="+", default=[32, 28])
    args = parser.parse_args()
    npu.set_device(dist.get_node_local_rank())
    dist.init_process_group("hccl")
    try:
        control = dist.new_group(backend="gloo")
        reference = {}
        for cores in args.cores:
            check_grid(cores, control, reference)
    finally:
        dist.destroy_process_group()
