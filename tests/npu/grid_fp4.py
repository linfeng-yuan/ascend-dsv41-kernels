"""Check both standalone FP4 paths on TP8, including the four final 512-column jobs on 28/56."""

import argparse

import torch
import torch.distributed as dist
from aot_track_f import BF, F, H, U, fixture, limited_stream
from torch_npu import npu

from dsv41_kernels.comm import UbMemWindowContext
from dsv41_kernels.fused_layer.group_compose import track_f_variants
from dsv41_kernels.moe import TP8FP4MoERunner


def check(spec, name, win, ctrl, grids):
    device = npu.current_stream().device
    rows = spec.layer_spec.num_tokens
    draft = rows == 5
    topk = 3 if draft else 6
    _, _, _, _, weights, front = fixture(spec, device, layers=1)[0]
    x = torch.randn(rows, H, dtype=BF, device=device) * 0.1
    ids = torch.arange(rows * topk, dtype=torch.int32, device=device).reshape(rows, topk)
    prob = torch.rand(rows, topk, dtype=F, device=device)
    # Sweep unique expert counts, keeping all IDs within a token distinct.
    routes = [(i, ids % i) for i in range(topk, rows * topk + 1)]
    packed = (front.activation, front.activation_scale[: rows * 160])
    npu.synchronize()
    reference = {}
    for n in grids:
        with limited_stream(n):
            runner = TP8FP4MoERunner(draft=draft)
            if win.rank == 0:
                print(name, "standalone", n, "start", flush=True)

            def compare(case, y, n=n):
                raw = y.view(U).cpu()
                if case not in reference:
                    reference[case] = raw
                flags = torch.tensor(
                    [
                        int((raw != reference[case]).sum()),
                        int(not torch.isfinite(raw.view(BF)).all()),
                        int(not raw.any()),
                    ]
                )
                dist.all_reduce(flags, group=ctrl)
                if flags.any():
                    raise AssertionError((name, n, case, "byte differences / nonfinite / empty", flags.tolist()))

            for unique, selected in routes:
                compare(unique, runner.run_local(x, selected, prob, weights))
            dist.barrier(group=ctrl)
            for _ in range(8):
                compare("W4B", runner.run(x, weights, win, packed_activation=packed))
            if win.rank == 0:
                print(name, "standalone", n, "TP8 byte_diffs=0", len(routes), "local cases + 8 W4B", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--grids", nargs="+", type=int, default=[32, 28], choices=[28, 32, 36])
    options = parser.parse_args()
    npu.set_device(dist.get_node_local_rank())
    dist.init_process_group("hccl")
    try:
        group = dist.new_group(backend="gloo")
        window = UbMemWindowContext.create(dist.group.WORLD, group, dist.get_rank())
        assert window is not None
        try:
            for spec, name in track_f_variants().items():
                if name != "track_f_tail":
                    check(spec, name, window, group, options.grids)
        finally:
            window.close()
    finally:
        dist.destroy_process_group()
