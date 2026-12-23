"""Optional CPU-only checks using PyTorch and the Triton interpreter.

Run this file explicitly in a fresh process with TRITON_INTERPRET=1.
The interpreter exercises the kernel bodies, bypassing NPU dispatch checks.
"""

import sys
from types import SimpleNamespace

import pytest
import torch
from triton.runtime.interpreter import InterpretedFunction

from dsv41_kernels.engram import pack_wkv
from dsv41_kernels.engram import state_triton as es
from dsv41_kernels.fused_layer.spec import BackEndKind, FrontEndKind, FusedLayerSpec
from dsv41_kernels.moe import FP4MoEWeights, TP8FP4MoERunner, local_fp4, tp8_fp4_runner
from dsv41_kernels.spec_decode import dspark_glue as dg
from dsv41_kernels.spec_decode import pack_draft_fc, pack_lmhead
from dsv41_kernels.spec_decode import step_staging as st


@pytest.fixture(scope="module", autouse=True)
def cpu_only():
    if not isinstance(st._opt41_target_inputs, InterpretedFunction):
        pytest.fail("Set TRITON_INTERPRET=1 before starting pytest")
    with torch.device("cpu"):
        yield


def test_fusion_configs():
    front = FrontEndKind.R21_MLA
    back = BackEndKind.W4A_N1_FULL
    target = FusedLayerSpec(6, front, back, False)
    draft = FusedLayerSpec(5, front, back, True, quant_mode=0, projection_stride=5, w4b_gsf_stride=5)
    assert len({target, draft}) == 2 and not hasattr(target, "__dict__")
    with pytest.raises(ValueError):
        FusedLayerSpec(5, front, back, False)
    with pytest.raises(ValueError):
        FusedLayerSpec(6, FrontEndKind.SOURCE_CONSUMER_SHORT, back, False)


@pytest.mark.parametrize(
    ("draft", "tokens", "capturing"),
    [(False, n, False) for n in (1, 5, 6, 7, 35, 2048, 2049)] + [(True, 1, False), (True, 5, False), (True, 7, True)],
)
@pytest.mark.parametrize("n", [28, 32, 36])
def test_tp8_fp4_local_padding_and_dispatch(monkeypatch, draft, tokens, capturing, n):
    rows, experts, topk = (5, 128, 3) if draft else (6, 384, 6)
    cols = 5120
    groups = (tokens + rows - 1) // rows
    batched = not draft and 6 < tokens <= 2048 and not capturing
    sizes = (
        experts * 576 * cols // 2,
        experts * 576 * 160,
        experts * cols * 160,
        experts * cols * 10,
    )
    weights = FP4MoEWeights(*(torch.empty(size, device="meta", dtype=torch.uint8) for size in sizes))
    x = torch.ones(tokens, cols, dtype=torch.bfloat16)
    ids = (torch.arange(tokens)[:, None] % 4 + torch.arange(topk)).to(torch.int32)
    prob = torch.full((tokens, topk), 0.25, dtype=torch.float32)
    launch_sizes = []
    seen_ids = []
    seen_prob = []

    def compile_local(config, *, draft: bool, batched: bool, grid):
        assert (grid.num_aic, grid.num_aiv) == (n, 2 * n)
        assert draft == runner.draft
        assert config.pramp_mode == 0

        def launch(*args):
            group_ids = args[0]
            probabilities, out, hidden, factor = args[11], *args[-3:]
            assert group_ids.shape[1] == rows * topk and hidden.shape[1:] == (rows, cols)
            assert group_ids.shape[0] == (groups if batched else 1)
            assert args[3] is weights.w13 and args[8] is weights.w2
            assert factor == 1.5
            launch_sizes.append(group_ids.shape[0])
            seen_ids.extend(group_ids.tolist())
            seen_prob.extend(probabilities.tolist())
            out.copy_(hidden * 2)

        return launch

    quota = {"cube_core_num": 28, "vector_core_num": 55}
    npu = SimpleNamespace(
        is_current_stream_capturing=lambda: capturing,
        current_stream=lambda: None,
        get_stream_limit=lambda stream: quota,
    )
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu=npu))
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    monkeypatch.setattr(tp8_fp4_runner, "check_device", lambda *args: None)
    monkeypatch.setattr(local_fp4, "compile_local_fp4", compile_local)
    runner = TP8FP4MoERunner(draft=draft)
    with pytest.raises(RuntimeError, match="Insufficient MIX stream quota"):
        runner.run_local(x, ids, prob, weights, routed_scaling_factor=1.5)
    assert not launch_sizes
    quota.update(cube_core_num=n, vector_core_num=2 * n)
    if capturing:
        with pytest.raises(ValueError, match="capture token"):
            runner.run_local(x, ids, prob, weights)
    out = runner.run_local(x, ids, prob, weights, routed_scaling_factor=1.5, capture=object() if capturing else None)
    torch.testing.assert_close(out, x * 2)
    assert launch_sizes == ([groups] if batched else [1] * groups)
    assert torch.tensor(seen_ids).view(-1, topk)[:tokens].tolist() == ids.tolist()
    assert torch.tensor(seen_prob).view(-1, topk)[:tokens].tolist() == prob.tolist()
    if tokens % rows:
        live = tokens % rows * topk
        tail = seen_ids[-1][live:]
        assert set(tail).isdisjoint(seen_ids[-1][:live])
        assert len(tail) == rows * topk - live and all(0 <= expert < experts for expert in tail)
        assert max(tail.count(expert) for expert in tail) <= rows
        assert seen_prob[-1][live:] == [0.0] * len(tail)


def test_weight_packing():
    for shape, pack, tiles, order in [
        ((3200, 6144), pack_wkv, (25, 192, 8, 16, 32), (0, 2, 3, 1, 4)),
        ((640, 15360), pack_draft_fc, (20, 24, 20, 32, 32), (0, 3, 1, 2, 4)),
    ]:
        encoded = torch.randint(0, 256, shape, dtype=torch.uint8)
        packed = pack(encoded.view(torch.float8_e4m3fn))
        assert packed.is_contiguous() and packed.dtype == torch.uint8
        assert torch.equal(packed.view(tiles).permute(order).reshape(shape), encoded)


def test_vocab_pack():
    w = torch.empty(16160, 5120, dtype=torch.bfloat16).random_(-128, 128)
    packed = pack_lmhead(w)
    restored = packed.view(128, 20, 16, 128, 16).permute(0, 3, 1, 2, 4).reshape(16384, 5120)
    assert torch.equal(restored[:16160], w)
    assert torch.count_nonzero(restored[16160:]) == 0


def test_state():
    i32 = torch.int32
    hist = torch.empty(4, 3, dtype=i32)
    graph = torch.empty(5, dtype=i32)
    valid = torch.empty(1, dtype=i32)
    es._gather_lookback_kernel[(4,)](
        hist,
        torch.tensor([1, 0]),
        torch.tensor([0, 4]),
        torch.arange(16).view(2, 8),
        8,
        2,
        3,
        4,
        torch.tensor([0, 2, 5]),
        graph,
        valid,
        5,
    )
    assert hist.tolist() == [[11, 10, 9], [-1] * 3, [-1] * 3, [-1] * 3]
    assert graph.tolist() == [0, 2, 5, 5, 5] and valid.item() == 5
    slots = torch.arange(18).reshape(3, 6)
    es._pad_v2_replayed_slots_kernel[(2,)](
        slots,
        6,
        torch.tensor([0, 2]),
        torch.tensor([0, 4, 6]),
        torch.tensor([9, 10, 11, 12, 3, 4]),
        torch.tensor([10, 0]),
        2,
        -1,
        2,
        1024,
    )
    assert slots.tolist() == [[0, -1, -1, 3, 4, 5], [6, 7, 8, 9, 10, 11], [12, -1, -1, 15, 16, 17]]


def test_target():
    ids = torch.full((6,), 99, dtype=torch.int32)
    pos = torch.empty(6, dtype=torch.int64)
    seq = torch.empty(4, dtype=torch.int32)
    pad = torch.ones(6, dtype=torch.bool)
    logits = torch.empty_like(pos)
    for prompt, expected in [(13, [99] * 6), (10, [99, 5, 6, 7, 8, 9]), (7, [31, 5, 6, 7, 8, 9])]:
        st._opt41_target_inputs[(1,)](
            torch.tensor([1]),
            torch.tensor([12, 7]),
            torch.tensor([23, 31]),
            torch.arange(10),
            torch.tensor([2, prompt]),
            pos,
            seq,
            ids,
            pad,
            logits,
            4,
        )
        assert ids.tolist() == expected
        assert pos.tolist() == list(range(7, 13)) and seq.tolist() == [13, 0, 0, 0]
        assert not pad.any() and logits.tolist() == list(range(6))


def test_glue():
    padding = torch.empty(12, dtype=torch.bool)
    dg._padding[(1,)](padding, 5, 12)
    assert padding.tolist() == [False] * 5 + [True] * 7
    d, v = torch.empty(2, 1, dtype=torch.int64)
    dg._draft_counts[(1,)](
        torch.tensor([[1] * 5, [3, 4, 5, -1, -1]]), torch.tensor([-1]), torch.tensor([0, 3]), d, v, 2
    )
    assert (d.item(), v.item()) == (3, 2)
    x = torch.arange(5 * 5120).reshape(5, 5120).remainder(71).to(torch.bfloat16)
    out = torch.empty((5, 4, 5120), dtype=x.dtype)
    mix = torch.empty((5, 4), dtype=torch.float32)
    mask = torch.empty(5, dtype=torch.bool)
    dg._init_hc[(25,)](x, torch.arange(5), out, mix, mask, 1, 3)
    assert mask.tolist() == [False, True, True, True, False]
    assert torch.equal(out, x[:, None, :].expand_as(out)) and mix.tolist() == [[1.0, 0.0, 0.0, 0.0]] * 5
    mean = torch.empty_like(x)
    dg._mean4[(50,)](out, mean)
    assert torch.equal(mean, x)


def test_hash_lookup():
    from dsv41_kernels.engram.embedding_triton import _opt67_hash_pair6, _pair_lookup6
    from dsv41_kernels.engram.hash_triton import _engram_hash6

    i32 = torch.int32
    inp = (
        torch.tensor([5, 3, 20, 1, 6, 7], dtype=i32),
        torch.tensor([7, 8, 2, 3, 4, 5]),
        torch.tensor([0, 2, 2, 5, 5], dtype=i32),
        torch.tensor([5], dtype=i32),
        torch.tensor([[8, 3, 4], [-1, -1, -1], [9, 7, -1], [-1, -1, -1]], dtype=i32),
        torch.arange(32, dtype=i32),
        torch.tensor([[7, 11, 13, 17], [19, 23, 29, 31]]),
        torch.full((2, 24), 13, dtype=torch.int64),
        torch.arange(48).view(2, 24) % 3,
    )
    hashes = torch.empty((6, 2, 24), dtype=i32)
    active = torch.zeros(6, dtype=torch.bool)
    _engram_hash6[(36,)](*inp, hashes, active, 0, 20, 21, 4, 3, False)
    assert active.tolist() == [True, True, False, True, True, False]
    w = torch.arange(14 * 256).remainder(117).to(torch.int8).reshape(14, 256)
    s = torch.ones((14, 8), dtype=torch.float32)
    split = torch.empty(12, 3, 256, dtype=torch.bfloat16)
    fused = torch.empty_like(split)
    for head in (0, 6, 15, 21):
        mask = torch.empty_like(active)
        _pair_lookup6[(36,)](w, s, -w, s, hashes, split, 0, 14, 1, 15, head, False)
        _opt67_hash_pair6[(18,)](*inp, fused, mask, w, s, -w, s, 0, 14, 1, 15, 0, 20, 21, 4, 3, head, False)
        assert torch.equal(mask, active) and torch.equal(split, fused)
        for layer, lower in enumerate((0, 1)):
            h = hashes[:, layer, head : head + 3] - lower
            owned = (h >= 0) & (h < 14)
            ref = torch.where(owned[:, :, None], (w if not layer else -w)[h.clamp(0, 13)], 0)
            assert torch.equal(fused[6 * layer : 6 * (layer + 1)], ref.to(torch.bfloat16))


def test_draft_stage():
    i, i64, bf = torch.int32, torch.int64, torch.bfloat16
    computed = torch.tensor([0, 10], dtype=i)
    last = torch.zeros(2, dtype=i64)
    bins = torch.zeros(2, 129280, dtype=i)
    history = torch.zeros(2, 32, dtype=i)
    total = torch.tensor([0, 10], dtype=i)
    aux = tuple(torch.full((6, 5120), j, dtype=bf) for j in range(3))
    query_ids = torch.empty(5, dtype=i)
    query_pos = torch.empty(5, dtype=i64)
    query_start = torch.empty(3, dtype=i)
    query_lens = torch.empty(2, dtype=i)
    query_slots = torch.empty(16, dtype=i)
    padding = torch.empty(16, dtype=torch.bool)
    context_pos = torch.empty(6, dtype=i64)
    context_slots = torch.empty(6, dtype=i)
    sample_idx, sample_pos, sample_req = torch.empty(3, 10, dtype=i64)
    temp = torch.zeros(2)
    seeds = torch.zeros(2, dtype=i64)
    staging = torch.empty(6, 15360, dtype=bf)
    st._opt41_stage_draft[(64,)](
        torch.tensor([1], dtype=i),
        torch.tensor([4, 8, 4, 4, 0, 0]),
        torch.tensor([4], dtype=i),
        torch.tensor([2], dtype=i),
        computed,
        last,
        bins,
        history,
        total,
        torch.tensor([40, 41], dtype=i),
        torch.tensor([1.0, 0.8]),
        torch.tensor([60, 61]),
        torch.arange(10, 16),
        torch.tensor([[2, 3, 7, 9]], dtype=i),
        *aux,
        query_ids,
        query_pos,
        query_start,
        query_lens,
        query_slots,
        padding,
        context_pos,
        context_slots,
        sample_idx,
        sample_pos,
        sample_req,
        temp,
        seeds,
        staging,
        2,
        16,
        32,
        99,
        8,
        8,
        4,
        32,
        129280,
        -1,
    )
    assert torch.equal(staging, torch.cat(aux, dim=1))
    assert computed.tolist() == total.tolist() == [0, 14]
    assert history[1, 10:14].tolist() == [4, 8, 4, 4] and last.tolist() == [0, 4]
    assert bins.sum() == 4 and bins[1, 4] == 3 and bins[1, 8] == 1
    assert query_ids.tolist() == [4, 99, 99, 99, 99] and query_pos.tolist() == list(range(14, 19))
    assert query_start.tolist() == [0, 5, 5] and query_lens.tolist() == [19, 0]
    assert query_slots.tolist() == [30, 31, 56, 57, 58] + [-1] * 11 and padding.tolist() == [False] * 5 + [True] * 11
    assert context_pos.tolist() == [10, 11, 12, 13, 0, 0] and context_slots.tolist() == [26, 27, 28, 29, -1, -1]
    assert sample_idx.tolist() == list(range(5)) + [0] * 5 and sample_req.tolist() == [1] * 5 + [-1] * 5
    assert sample_pos.tolist() == list(range(15, 20)) + [0] * 5 and seeds.tolist() == [0, 61]


def test_greedy():
    from dsv41_kernels.spec_decode.rejection_sampler import (
        _opt65_finish,
        _opt65_rows,
        _r22_finish_greedy,
        _r22_local_winners,
    )

    logits = torch.zeros((6, 16160), dtype=torch.bfloat16)
    logits[:, 16159] = 1
    pairs = torch.empty(8, 6, 8, 2)
    _r22_local_winners[(48,)](logits, pairs[0])
    pairs[1:] = pairs[0]
    pairs[1, 1, 0, :] = torch.tensor([5.0, 2.0])
    pairs[7, 1, 0, :] = torch.tensor([5.0, 9.0])
    inp = (
        torch.tensor([0, 16159, 16162, 3, 7, 9], dtype=torch.int32),
        torch.arange(8, 14),
        torch.arange(6),
        torch.arange(6, dtype=torch.int32),
        torch.tensor([0]),
        torch.tensor([7]),
        torch.tensor([14]),
    )
    sampled = torch.full((6,), -1, dtype=torch.int64)
    count, rej = torch.zeros((2, 1), dtype=torch.int32)
    _r22_finish_greedy[(1,)](pairs, *inp, sampled, count, rej)
    assert (count.item(), rej.item()) == (3, 3) and sampled[:3].tolist() == [16159, 16162, 16159]
    work = torch.zeros(32, dtype=torch.int32)
    drafted, verified = torch.zeros((2, 1), dtype=torch.int64)
    _opt65_rows[(8,)](
        pairs.permute(1, 0, 2, 3).contiguous(),
        *inp,
        work,
        torch.tensor([2, 3, -1, 4, 6]),
        torch.tensor([0, 4]),
        drafted,
        verified,
    )
    sampled.fill_(-1)
    count.zero_()
    rej.zero_()
    _opt65_finish[(1,)](work, sampled, count, rej)
    assert (drafted.item(), verified.item()) == (4, 3)
    assert (count.item(), rej.item()) == (3, 3) and sampled[:3].tolist() == [16159, 16162, 16159]


def test_rejection_prefix(monkeypatch):
    """Run the prefix ABI with two requests and a one-hot draft on CPU."""
    from dsv41_kernels.spec_decode import rejection_sampler as sampler

    # The CPU interpreter has no NPU. Keep all shape, stride and dtype checks active.
    def check_cpu(*operands):
        assert all(t is None or t.device.type == "cpu" for t in operands)

    monkeypatch.setattr(sampler, "check_device", check_cpu)
    inputs = dict(
        target_logits=torch.zeros(6, 8),
        target_argmax=torch.tensor([[2], [3], [4], [5], [6], [7]]),
        target_max=torch.ones(6, 1),
        target_sumexp=torch.ones(6, 1),
        draft_sampled=torch.tensor([-1, 2, 3, -1, 4, 6]),
        cu_num_logits=torch.tensor([0, 3, 6], dtype=torch.int32),
        positions=torch.arange(6),
        idx_mapping=torch.tensor([1, 0], dtype=torch.int32),
        temperature=torch.zeros(2),
        seeds=torch.tensor([31, 32]),
        steps=2,
    )
    sampled, accepted, target_lse, draft_lse = sampler.run_rejection_prefix(**inputs)
    assert accepted.tolist() == [2, 0]
    assert sampled[0, :2].tolist() == [2, 3] and sampled[1, 0] == 5
    assert target_lse.tolist() == draft_lse.tolist() == [0.0, 0.0]
    # Identical uniform target and draft distributions have ratio one.
    # The placeholder must still terminate the second request.
    stats = torch.full((6, 1), 8.0)
    dense = dict(
        inputs,
        temperature=torch.ones(2),
        target_max=torch.zeros(6, 1),
        target_sumexp=stats,
        draft_logits=torch.zeros(2, 2, 8),
        draft_max=torch.zeros(6, 1),
        draft_sumexp=stats,
        draft_sampled=torch.tensor([-1, 2, 3, -1, 4, -1]),
    )
    sampled, accepted, target_lse, draft_lse = sampler.run_rejection_prefix(**dense)
    assert accepted.tolist() == [2, 1] and sampled[0, :2].tolist() == [2, 3] and sampled[1, 0] == 4
    assert torch.equal(target_lse, draft_lse)
    torch.testing.assert_close(target_lse, torch.full((2,), 8.0).log())
    with pytest.raises(ValueError):
        sampler.run_rejection_prefix(**inputs, draft_logits=torch.zeros(2, 2, 8))
    with pytest.raises(ValueError):
        sampler.run_rejection_prefix(**inputs, synthetic_rates=torch.ones(2), cumulative_log_p=torch.zeros(6))
