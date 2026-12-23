# SPDX-License-Identifier: Apache-2.0
"""8-rank TP8 PoD .65 verification & ACL-Graph benchmark for in-place QLI-CP8 V2."""

from __future__ import annotations

import argparse
from datetime import timedelta
import os
import statistics
import time

import torch
import torch.distributed as dist
import torch_npu
from torch_npu import npu

from dsv41_kernels._internal.core_grid import CoreGrid
from dsv41_kernels.attention.qli_cp8 import (
    CANDIDATE_TOPK_BLOCKS,
    DEFAULT_C1_CP8_THRESHOLD,
    DEFAULT_C2_CP8_THRESHOLD,
    TOKEN_TOPK,
    allocate_qli_cp8_workspace,
    run_qli_cp8,
)
from dsv41_kernels.comm.config import EPOCH_OFFSET, UbMemConfig
from dsv41_kernels.comm.ubmem_runtime import UbMemWindowContext


def _read_epoch(window: torch.Tensor) -> int:
    return int(window[EPOCH_OFFSET : EPOCH_OFFSET + 8].view(torch.uint64).cpu().item())


def _try_cann_qli_reference(q, sf, w, key, scales, table, pos, cu, used, residual, *, ratio: int, candidate_source: bool):
    try:
        from vllm_ascend.ops import packaged_attention as ops
        from vllm_ascend.ops.triton.prepare_indexer_indices import prepare_indexer_indices
        from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton
        init_device_properties_triton()
    except Exception:
        return None
    rows = q.shape[0]
    pages = key.shape[0]
    page_rows = 128 // ratio
    pitch = key.stride(0)
    k_view = key.as_strided((pages, page_rows, 1, 64), (pitch, 64, 64, 1))
    ks_view = scales.as_strided((pages, page_rows, 1, 2, 2), (pitch, 4, 4, 2, 1))
    qs_view = sf.view(rows, 32, 2, 2)
    res_arg = residual if ratio == 2 else None
    cand_blks = CANDIDATE_TOPK_BLOCKS if candidate_source else -1
    cand_bsz = 8 if candidate_source else -1
    meta = ops.quant_lightning_indexer_metadata(
        cu_seqlens_q=cu,
        seqused_k=used,
        cmp_residual_k=res_arg,
        batch_size=1,
        max_seqlen_q=-1,
        max_seqlen_k=-1,
        num_heads_q=32,
        num_heads_k=1,
        head_dim=128,
        topk=TOKEN_TOPK,
        mask_mode=3,
        cmp_ratio=ratio,
        layout_q="TND",
        layout_k="PA_BBND",
        candidate_topk_blocks=cand_blks,
        candidate_block_size=cand_bsz,
    )

    def launch_raw():
        return ops.quant_lightning_indexer(
            q,
            k_view,
            w,
            qs_view,
            ks_view,
            TOKEN_TOPK,
            5,
            cu_seqlens_q=cu,
            seqused_k=used,
            cmp_residual_k=res_arg,
            block_table=table,
            metadata=meta,
            max_seqlen_q=-1,
            mask_mode=3,
            cmp_ratio=ratio,
            layout_q="TND",
            layout_k="PA_BBND",
            return_value=False,
            candidate_topk_blocks=cand_blks,
            candidate_block_size=cand_bsz,
        )

    def launch_full():
        indices, _, cand_out, cand_len = launch_raw()
        out_len = torch.empty((rows, 1), dtype=torch.int32, device=q.device)
        sel = prepare_indexer_indices(indices.squeeze(1), pos, ratio, lengths_output=out_len)
        return sel, out_len.view(rows), (cand_out.squeeze(1) if candidate_source else None), (
            cand_len.view(rows) if candidate_source else None
        )

    return launch_raw, launch_full


def _bench_graph(stream, launch_fn, cpu_group, *, warmup: int = 20, iters: int = 200, repeats: int = 5) -> tuple[float, float]:
    """Return (host_us, event_dev_us) per graph replay."""
    with npu.stream(stream):
        for _ in range(warmup):
            launch_fn()
        stream.synchronize()
        graph = npu.NPUGraph()
        with npu.graph(graph, stream=stream):
            launch_fn()
        stream.synchronize()
        host_times = []
        dev_times = []
        ev_start = npu.Event(enable_timing=True)
        ev_end = npu.Event(enable_timing=True)
        for _ in range(repeats):
            dist.barrier(group=cpu_group)
            stream.synchronize()
            t0 = time.perf_counter()
            ev_start.record(stream)
            for _ in range(iters):
                graph.replay()
            ev_end.record(stream)
            stream.synchronize()
            host_times.append((time.perf_counter() - t0) * 1e6 / iters)
            dev_times.append(ev_start.elapsed_time(ev_end) * 1e3 / iters)
        graph.reset()
    return statistics.median(host_times), statistics.median(dev_times)


def _make_npu_layer_inputs(rows: int, seq_len: int, ratio: int, device: torch.device, seed: int = 2026):
    torch.manual_seed(seed)
    size = seq_len // ratio
    residual_val = seq_len % ratio if ratio == 2 else 0
    page_rows = 128 // ratio
    num_pages = max(4, (size + page_rows - 1) // page_rows)
    data_bytes = 8192 // ratio
    scale_bytes = 512 // ratio
    pitch = ((data_bytes + scale_bytes + 511) // 512) * 512
    storage = torch.randint(0, 128, (num_pages, pitch), dtype=torch.uint8, device="cpu").to(device)
    key = storage[:, :data_bytes]
    scales = storage[:, data_bytes : data_bytes + scale_bytes]
    scales.fill_(124)

    q = torch.randint(0, 128, (rows, 32, 64), dtype=torch.uint8, device="cpu").to(device)
    sf = torch.full((rows, 32, 2, 2), 124, dtype=torch.uint8, device=device)
    w = (torch.rand((rows, 32), device="cpu") * 0.5 + 0.05).to(device=device, dtype=torch.float32)

    perm = torch.randperm(num_pages, device="cpu", dtype=torch.int32).view(1, -1).to(device)
    pos = torch.arange(seq_len - rows, seq_len, dtype=torch.int64, device=device)
    cu = torch.tensor([0, rows], dtype=torch.int32, device=device)
    used = torch.tensor([size], dtype=torch.int32, device=device)
    residual = torch.tensor([residual_val], dtype=torch.int32, device=device)
    return q, sf, w, key, scales, perm, pos, cu, used, residual


def _verify_cross_rank_consensus(tensor: torch.Tensor, cpu_group, tag: str) -> None:
    t_cpu = tensor.cpu()
    gathered = [torch.empty_like(t_cpu) for _ in range(8)]
    dist.all_gather(gathered, t_cpu, group=cpu_group)
    for r in range(1, 8):
        if not torch.equal(gathered[0], gathered[r]):
            diff = (gathered[0] != gathered[r]).sum().item()
            raise AssertionError(f"[{tag}] rank 0 vs rank {r} diverged on {diff} entries!")


def run_suite(args: argparse.Namespace) -> None:
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    assert world_size == 8, f"QLI-CP8 requires 8 ranks, got {world_size}"

    torch.npu.set_device(local_rank)
    device = torch.device(f"npu:{local_rank}")
    dist.init_process_group(backend="hccl", timeout=timedelta(seconds=300))
    cpu_group = dist.new_group(backend="gloo", timeout=timedelta(seconds=300))
    stream = npu.Stream()
    default_stream = npu.Stream()
    rows = args.rows
    ws = allocate_qli_cp8_workspace(rows, device)

    # Pre-build golden CANN references on unlimited stream (once per seq_len, layer)
    golden_cache = {}

    try:
        for num_aic in args.cores:
            props = npu.get_device_properties(local_rank)
            if num_aic > props.cube_core_num:
                if rank == 0:
                    print(f"[SKIP] num_aic={num_aic} > device cube_core_num={props.cube_core_num}", flush=True)
                continue
            grid = CoreGrid(num_aic, 2 * num_aic)
            npu.set_stream_limit(stream, grid.num_aic, grid.num_aiv)
            with npu.stream(stream):
                runtime = UbMemWindowContext.create(
                    dist.group.WORLD,
                    cpu_group,
                    rank,
                    UbMemConfig(enable_large_ag_2d=False, enable_engram_ag_2d=False, enable_zb_ag=False),
                )
            if runtime is None:
                raise RuntimeError(f"UbMemWindowContext.create failed on rank {rank} for grid {grid}")
            if rank == 0:
                print(f"\n================ GRID {grid.num_aic} AIC / {grid.num_aiv} AIV ================", flush=True)
                print(
                    f"{'Len':>7} | {'Layer':<11} | {'CANN_raw':>8} | {'CANN+srt':>8} | {'CP8_dev':>8} | {'Spd(srt)':>8} | {'Parity':<22}",
                    flush=True,
                )
                print("-" * 92, flush=True)

            try:
                for seq_len in args.lengths:
                    layer_results = {}
                    for name, ratio, is_cand, thresh in (
                        ("C2(L2/8/14)", 2, False, DEFAULT_C2_CP8_THRESHOLD),
                        ("C1(L20)", 1, True, DEFAULT_C1_CP8_THRESHOLD),
                    ):
                        cache_key = (seq_len, name)
                        if cache_key not in golden_cache:
                            inputs = _make_npu_layer_inputs(rows, seq_len, ratio, device, seed=2026 + seq_len + ratio)
                            q, sf, w, key, scales, table, pos, cu, used, residual = inputs
                            cann_pair = _try_cann_qli_reference(
                                q, sf, w, key, scales, table, pos, cu, used, residual, ratio=ratio, candidate_source=is_cand
                            )
                            with npu.stream(default_stream):
                                ref_out, ref_len, ref_cand, ref_clen = cann_pair[1]()
                                default_stream.synchronize()
                            _, raw_dev = _bench_graph(default_stream, cann_pair[0], cpu_group, warmup=10, iters=args.iters)
                            _, full_dev = _bench_graph(default_stream, cann_pair[1], cpu_group, warmup=10, iters=args.iters)
                            golden_cache[cache_key] = (inputs, ref_out, ref_len, ref_cand, ref_clen, raw_dev, full_dev)

                        inputs, ref_out, ref_len, ref_cand, ref_clen, raw_dev, full_dev = golden_cache[cache_key]
                        q, sf, w, key, scales, table, pos, cu, used, residual = inputs
                        out_cp8 = torch.full((rows, TOKEN_TOPK), -9, dtype=torch.int32, device=device)
                        len_cp8 = torch.zeros((rows,), dtype=torch.int32, device=device)
                        cand_cp8 = torch.full((rows, CANDIDATE_TOPK_BLOCKS), -9, dtype=torch.int32, device=device)
                        clen_cp8 = torch.zeros((rows,), dtype=torch.int32, device=device)

                        def launch_cp8():
                            run_qli_cp8(
                                q,
                                sf,
                                w,
                                key,
                                scales,
                                table,
                                pos,
                                cu,
                                used,
                                residual,
                                ws,
                                out_cp8,
                                len_cp8,
                                ratio=ratio,
                                candidate_source=is_cand,
                                cand_out=cand_cp8 if is_cand else None,
                                cand_lengths=clen_cp8 if is_cand else None,
                                ubmem_window=runtime.window,
                                rank=rank,
                                cp8_enabled=True,
                                cp8_threshold=thresh,
                                grid=grid,
                            )

                        epoch_before = _read_epoch(runtime.window)
                        with npu.stream(stream):
                            launch_cp8()
                            stream.synchronize()
                        epoch_after = _read_epoch(runtime.window)
                        size = seq_len // ratio
                        expected_epoch_delta = 1 if size > thresh else 0
                        assert epoch_after - epoch_before == expected_epoch_delta, (
                            f"{name} L={seq_len}: epoch delta={epoch_after - epoch_before} != {expected_epoch_delta}"
                        )

                        _verify_cross_rank_consensus(out_cp8, cpu_group, f"{name}-L{seq_len}-tok")
                        _verify_cross_rank_consensus(len_cp8, cpu_group, f"{name}-L{seq_len}-len")
                        if is_cand:
                            _verify_cross_rank_consensus(cand_cp8, cpu_group, f"{name}-L{seq_len}-cand")
                            _verify_cross_rank_consensus(clen_cp8, cpu_group, f"{name}-L{seq_len}-clen")

                        tok_eq = torch.equal(out_cp8, ref_out) and torch.equal(len_cp8, ref_len)
                        cand_eq = True
                        if is_cand:
                            # Compare valid block sets (our cand_cp8 is sorted ascending; CANN r_cand is unsorted)
                            cand_eq = torch.equal(clen_cp8, ref_clen)
                            if cand_eq:
                                for r in range(rows):
                                    bc = int(ref_clen[r].item())
                                    if not torch.equal(cand_cp8[r, :bc], ref_cand[r, :bc].sort().values):
                                        cand_eq = False
                                        break
                        parity_str = "0-ULP EXACT vs CANN" if (tok_eq and cand_eq) else f"tok={tok_eq} cand={cand_eq}"

                        _, cp8_dev = _bench_graph(stream, launch_cp8, cpu_group, warmup=20, iters=args.iters)
                        sp = full_dev / cp8_dev if cp8_dev > 0 else float("nan")
                        layer_results[name] = (raw_dev, full_dev, cp8_dev)
                        if rank == 0:
                            print(
                                f"{seq_len:>7} | {name:<11} | {raw_dev:>8.2f} | {full_dev:>8.2f} | {cp8_dev:>8.2f} | {sp:>7.2f}x | {parity_str:<22}",
                                flush=True,
                            )

                    if rank == 0:
                        c2_raw, c2_full, c2_cp8 = layer_results["C2(L2/8/14)"]
                        l20_raw, l20_full, l20_cp8 = layer_results["C1(L20)"]
                        tot_raw = 3.0 * c2_raw + l20_raw
                        tot_full = 3.0 * c2_full + l20_full
                        tot_cp8 = 3.0 * c2_cp8 + l20_cp8
                        print(
                            f"{seq_len:>7} | {'4L TOTAL':<11} | {tot_raw:>8.2f} | {tot_full:>8.2f} | {tot_cp8:>8.2f} | {tot_full/tot_cp8:>7.2f}x | saved={tot_full-tot_cp8:.1f} us",
                            flush=True,
                        )
            finally:
                runtime.close()
                npu.reset_stream_limit(stream)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=6)
    parser.add_argument("--cores", type=int, nargs="+", default=[32, 28, 36])
    parser.add_argument("--lengths", type=int, nargs="+", default=[4096, 16384, 32768, 65536, 131072])
    parser.add_argument("--iters", type=int, default=200)
    run_suite(parser.parse_args())
