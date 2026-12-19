"""Opt-in torchrun test on one isolated eight-rank 950DT group.

Capture UbMem, Engram lookback and target staging together. Change the data
between replays and cross the eight-slot epoch boundary twice.
"""

import torch
import torch.distributed as dist
from torch_npu import npu

from dsv41_kernels import check_compatibility
from dsv41_kernels.comm import UbMemWindowContext
from dsv41_kernels.engram import gather_lookback
from dsv41_kernels.spec_decode import run_opt41_target_staging


def check_replay(ctx: UbMemWindowContext, device: torch.device) -> None:
    """Compare every replay against host values with no floating-point tolerance."""
    x = torch.full((6, 640), ctx.rank + 1, device=device, dtype=torch.bfloat16)
    reduced = torch.empty_like(x)
    mapping = torch.zeros(1, device=device, dtype=torch.int32)
    computed = torch.full_like(mapping, 3)
    tokens = torch.arange(32, device=device, dtype=torch.int32).view(1, 32)
    history = torch.empty(4, 3, device=device, dtype=torch.int32)
    last = torch.tensor([[77]], device=device, dtype=torch.int64)
    drafts = torch.arange(5, device=device, dtype=torch.int32).view(1, 5)
    prefill = torch.zeros_like(mapping)
    positions = torch.empty(6, device=device, dtype=torch.int64)
    lengths = torch.empty(4, device=device, dtype=torch.int32)
    ids = torch.empty(6, device=device, dtype=torch.int32)
    padding = torch.empty(6, device=device, dtype=torch.bool)

    def step():
        ctx.all_reduce(x, reduced)
        gathered = ctx.all_gather_last_dim_2d(x)
        gather_lookback(history, mapping, computed, tokens, num_reqs=1)
        indices = run_opt41_target_staging(mapping, computed, last, drafts, prefill, positions, lengths, ids, padding)
        if indices is None:
            raise RuntimeError("Fixed target staging declined the test layout")
        return gathered, indices

    stream = npu.Stream()
    stream.wait_stream(npu.current_stream())
    with npu.stream(stream):
        step()
        npu.synchronize()
        graph = npu.NPUGraph()
        with npu.graph(graph, stream=stream):
            gathered, indices = step()
        errors = []
        try:
            for iteration in range(17):
                start = 3 + iteration
                x.fill_(ctx.rank + 1 + iteration)
                computed.fill_(start)
                last.fill_(77 + iteration)
                graph.replay()
                npu.synchronize()
                expected = torch.arange(1, 9, dtype=torch.int32) + iteration
                expected_gather = expected.view(1, 8, 1).expand(6, 8, 640).to(torch.bfloat16)
                checks = {
                    "reduce": torch.equal(reduced.cpu(), torch.full_like(x, 36 + iteration * 8, device="cpu")),
                    "gather": torch.equal(gathered.cpu().view(6, 8, 640), expected_gather),
                    "history": history.tolist() == [[start - 1, start - 2, start - 3], *[[-1] * 3] * 3],
                    "ids": ids.tolist() == [77 + iteration, 0, 1, 2, 3, 4],
                    "positions": positions.tolist() == list(range(start, start + 6)),
                    "lengths": lengths.tolist() == [start + 6, 0, 0, 0],
                    "padding": not any(padding.tolist()),
                    "logits": indices.tolist() == list(range(6)),
                }
                errors.extend((iteration, name) for name, ok in checks.items() if not ok)
        finally:
            npu.synchronize()
            graph.reset()
    # Finish the same collective sequence on every rank before raising.
    failed = torch.tensor([int(bool(errors))], dtype=torch.int32, device=device)
    dist.all_reduce(failed)
    if failed.item():
        raise AssertionError(f"TP8 replay mismatch on {failed.item()} ranks. Rank {ctx.rank} errors {errors}")


def main() -> None:
    """Use the local rank within the eight devices selected by the test operator."""
    device = torch.device("npu", dist.get_node_local_rank())
    npu.set_device(device)
    dist.init_process_group("hccl")
    try:
        if dist.get_world_size() != 8:
            raise RuntimeError("This test requires a single TP8 group")
        report = check_compatibility(device)
        ready = torch.tensor([int(report.eligible_950dt_tp8)], device=device, dtype=torch.int32)
        dist.all_reduce(ready)
        if ready.item() != 8:
            raise RuntimeError(f"TP8 capability check failed. Local report {report}")
        ctx = UbMemWindowContext.create(dist.group.WORLD, None, dist.get_rank())
        if ctx is None:
            raise RuntimeError("Unable to create a TP8 window")
        try:
            check_replay(ctx, device)
        finally:
            ctx.close()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
