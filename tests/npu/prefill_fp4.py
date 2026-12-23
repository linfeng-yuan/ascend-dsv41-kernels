# SPDX-License-Identifier: Apache-2.0
"""Compare real packed TP8 weights or synthetic FP4 planes with the six-row local kernel."""

import argparse
import importlib.util
import json
import statistics
import sys
from pathlib import Path

import torch
from torch_npu import npu

from dsv41_kernels.moe import FP4MoEWeights, TP8FP4MoERunner


def reference_runner(path):
    name = "dsv41_kernels.moe.reference_runner"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod.TP8FP4MoERunner()


def timed(fn, *args):
    start, end = npu.Event(enable_timing=True), npu.Event(enable_timing=True)
    start.record()
    out = fn(*args)
    end.record()
    end.synchronize()
    return out, start.elapsed_time(end)


@torch.inference_mode()
def main(args):
    npu.set_device(0)
    print("stream", npu.get_stream_limit(npu.current_stream()), flush=True)
    torch.manual_seed(57)
    old = reference_runner(args.reference)
    new = TP8FP4MoERunner()
    stream = npu.Stream()
    if args.cores:
        if args.cores > npu.get_device_properties(0).cube_core_num:
            raise ValueError("Requested AIC quota exceeds physical core count")
        npu.set_stream_limit(stream, args.cores, args.cores * 2)
    print("candidate quota", npu.get_stream_limit(stream), flush=True)

    def candidate_time(*inp):
        with npu.stream(stream):
            return timed(new.run_local, *inp)

    def random_bytes(size, low=0, high=256):
        return torch.randint(low, high, (size,), dtype=torch.uint8).npu()

    if args.fixture:
        fixture = torch.load(args.fixture, map_location="cpu", weights_only=True)
        w = FP4MoEWeights(*(fixture[p].npu() for p in ("w13", "s13", "w2", "s2")))
    else:
        w = FP4MoEWeights(
            random_bytes(384 * 576 * 2560),
            random_bytes(384 * 576 * 160, 119, 123),
            random_bytes(384 * 5120 * 160),
            random_bytes(384 * 5120 * 10, 119, 123),
        )
        w.w2.view(384, 16, 5, 320, 32)[:, :, 4, :, 16:].zero_()
        w.s2.view(384, 16, 5, 320, 2)[:, :, 4, :, 1].fill_(127)

    errors = 0
    for t in args.tokens:
        for kind in args.routing:
            if args.fixture:
                x, ids, probs = (fixture[k][:t].npu() for k in ("x", "ids", "prob"))
                assert x.shape[0] == t
            else:
                x = torch.randn(t, 5120, dtype=torch.bfloat16).npu()
                ids = torch.rand(t, 384).topk(6, dim=-1).indices
                if kind == "hot":
                    ids = torch.tensor([1, 9, 80, 147, 312, 366]).repeat(t, 1)
                if kind == "mixed":
                    ids = torch.rand(t, 8).topk(6, dim=-1).indices
                ids = ids.to(torch.int32).npu()
                probs = torch.softmax(torch.randn(t, 6), dim=1).npu()
            inp = (x, ids, probs, w)
            base, _ = timed(old.run_local, *inp)
            print(f"reference ready T={t} {kind}", flush=True)
            candidate, _ = candidate_time(*inp)
            ref, out = base.cpu(), candidate.cpu()
            diff = (ref.float() - out.float()).abs()
            wrong = ref.view(torch.int16) != out.view(torch.int16)
            count = int(wrong.sum())
            errors += count
            a, b = [], []
            if not count:
                for _ in range(args.repeats):
                    a.append(timed(old.run_local, *inp)[1])
                    b.append(candidate_time(*inp)[1])
            receipt = dict(
                cores=npu.get_stream_limit(stream)["cube_core_num"],
                fixture=args.fixture is not None,
                tokens=t,
                routing=kind,
                errors=count,
                elements=out.numel(),
                max_abs=float(diff.max()),
                reference_ms=statistics.median(a) if a else None,
                candidate_ms=statistics.median(b) if b else None,
                samples=[a, b],
            )
            print(json.dumps(receipt), flush=True)
            if count:
                print(wrong.sum(1)[:24], ref[wrong][:12], out[wrong][:12], flush=True)
                if args.fail_fast:
                    return 1
            if not torch.isfinite(ref).all() or not torch.isfinite(out).all():
                raise AssertionError("nonfinite output")
    return int(errors != 0)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--reference", type=Path, required=True, help="Path to the original tp8_fp4_runner.py")
    p.add_argument("--fixture", type=Path)
    p.add_argument("--cores", type=int, choices=[28, 32, 36])
    p.add_argument("--tokens", type=int, nargs="+", default=[6, 7, 128, 512, 1024, 2048, 2049, 4096, 8192, 16384])
    p.add_argument("--routing", nargs="+", default=["spread", "hot", "mixed"])
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--fail-fast", action="store_true")
    sys.exit(main(p.parse_args()))
