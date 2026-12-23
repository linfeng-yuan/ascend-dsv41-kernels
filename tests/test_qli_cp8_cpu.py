# SPDX-License-Identifier: Apache-2.0
"""CPU bit-exact verification for 8-rank in-place QLI-CP8 (L2/8/14 C2 + L20 C1)."""

from __future__ import annotations

import pytest
import torch

from dsv41_kernels._internal.core_grid import SUPPORTED_AIC, CoreGrid
from dsv41_kernels.attention.qli_cp8 import (
    CANDIDATE_TOPK_BLOCKS,
    DEFAULT_C1_CP8_THRESHOLD,
    DEFAULT_C2_CP8_THRESHOLD,
    MAX_LOCAL_TOKENS,
    TOKEN_TOPK,
    bf16_to_order_key,
    rank_tile_range,
    reference_qli_cp1,
    reference_qli_cp8_simulate,
    ubmem_payload_bytes,
)
from dsv41_kernels.comm.config import SLOT_BYTES, WORLD_SIZE


def _make_inputs(rows, live, size, ratio, *, residual=0, mode="random", seed=2026):
    gen = torch.Generator().manual_seed(seed)
    if mode == "random":
        raw = torch.randn((rows, size), generator=gen, dtype=torch.bfloat16) * 4.0
        keys = bf16_to_order_key(raw)
    elif mode == "all_ties":
        raw = torch.full((rows, size), 1.5, dtype=torch.bfloat16)
        keys = bf16_to_order_key(raw)
    elif mode == "clustered_ties":
        palette = torch.tensor([-3.5, -0.0, 0.0, 0.25, 0.5, 1.0, 2.0, 2.0], dtype=torch.bfloat16)
        idx = torch.randint(0, palette.numel(), (rows, size), generator=gen)
        keys = bf16_to_order_key(palette[idx])
    elif mode == "tail_heavy":
        keys = torch.full((rows, size), 0x8000, dtype=torch.uint16)
        tail = min(size, 4096)
        raw_tail = torch.randn((rows, tail), generator=gen, dtype=torch.bfloat16).abs() + 1.0
        keys[:, size - tail :] = bf16_to_order_key(raw_tail)
    elif mode == "negative_scores":
        raw = -torch.rand((rows, size), generator=gen, dtype=torch.bfloat16) * 10.0 - 0.125
        keys = bf16_to_order_key(raw)
    else:
        raise ValueError(mode)
    total_orig = size * ratio + (residual if ratio == 2 else 0)
    pos = torch.arange(total_orig - live, total_orig - live + rows, dtype=torch.int64)
    cu = torch.tensor([0, live], dtype=torch.int32)
    used = torch.tensor([size], dtype=torch.int32)
    res = torch.tensor([residual], dtype=torch.int32)
    return keys, pos, cu, used, res


@pytest.mark.parametrize("size", [256, 512, 2048, 4096, 4224, 8192, 16384, 16512, 32768, 65536])
@pytest.mark.parametrize("mode", ["random", "all_ties", "clustered_ties", "tail_heavy", "negative_scores"])
def test_c2_cp8_exact_match_cp1(size: int, mode: str) -> None:
    keys, pos, cu, used, res = _make_inputs(6, 6, size, 2, residual=1, mode=mode)
    ref_out, ref_len, _, _ = reference_qli_cp1(keys, pos, cu, used, res, ratio=2, candidate_source=False)
    cp8_out, cp8_len, _, _ = reference_qli_cp8_simulate(
        keys, pos, cu, used, res, ratio=2, candidate_source=False, cp8_threshold=DEFAULT_C2_CP8_THRESHOLD
    )
    assert torch.equal(cp8_len, ref_len)
    assert torch.equal(cp8_out, ref_out)
    for r in range(6):
        c = int(cp8_len[r].item())
        if c > 1:
            assert (cp8_out[r, 1:c] > cp8_out[r, : c - 1]).all()
        if c < TOKEN_TOPK:
            assert (cp8_out[r, c:] == -1).all()


@pytest.mark.parametrize("size", [256, 512, 4096, 4224, 16384, 16512, 32768, 33024, 65536, 131072])
@pytest.mark.parametrize("mode", ["random", "all_ties", "clustered_ties", "tail_heavy"])
def test_l20_c1_cp8_exact_match_cp1(size: int, mode: str) -> None:
    keys, pos, cu, used, res = _make_inputs(6, 6, size, 1, mode=mode)
    ref_out, ref_len, ref_cand, ref_clen = reference_qli_cp1(keys, pos, cu, used, res, ratio=1, candidate_source=True)
    cp8_out, cp8_len, cp8_cand, cp8_clen = reference_qli_cp8_simulate(
        keys, pos, cu, used, res, ratio=1, candidate_source=True, cp8_threshold=DEFAULT_C1_CP8_THRESHOLD
    )
    assert torch.equal(cp8_len, ref_len)
    assert torch.equal(cp8_out, ref_out)
    assert ref_cand is not None and cp8_cand is not None
    assert ref_clen is not None and cp8_clen is not None
    assert torch.equal(cp8_clen, ref_clen)
    assert torch.equal(cp8_cand, ref_cand)
    for r in range(6):
        bc = int(cp8_clen[r].item())
        if bc > 1:
            assert (cp8_cand[r, 1:bc] > cp8_cand[r, : bc - 1]).all()
        if bc < CANDIDATE_TOPK_BLOCKS:
            assert (cp8_cand[r, bc:] == -1).all()


@pytest.mark.parametrize("rows,live", [(6, 4), (7, 7), (7, 5)])
@pytest.mark.parametrize("ratio,cand", [(2, False), (1, True)])
def test_partial_live_and_rows7(rows: int, live: int, ratio: int, cand: bool) -> None:
    size = 17021
    keys, pos, cu, used, res = _make_inputs(rows, live, size, ratio, residual=1, mode="clustered_ties")
    ref_out, ref_len, ref_cand, ref_clen = reference_qli_cp1(keys, pos, cu, used, res, ratio=ratio, candidate_source=cand)
    cp8_out, cp8_len, cp8_cand, cp8_clen = reference_qli_cp8_simulate(
        keys, pos, cu, used, res, ratio=ratio, candidate_source=cand, cp8_threshold=4096
    )
    assert torch.equal(cp8_len, ref_len)
    assert torch.equal(cp8_out, ref_out)
    for r in range(live, rows):
        assert cp8_len[r].item() == 0
        assert (cp8_out[r] == -1).all()
    if cand:
        assert torch.equal(cp8_clen, ref_clen)
        assert torch.equal(cp8_cand, ref_cand)
        for r in range(live, rows):
            assert cp8_clen[r].item() == 0
            assert (cp8_cand[r] == -1).all()


def test_sharding_and_ubmem_invariants() -> None:
    for num_tiles in (8, 9, 15, 64, 257, 512, 1024):
        ranges = [rank_tile_range(num_tiles, r, WORLD_SIZE) for r in range(WORLD_SIZE)]
        assert ranges[0][0] == 0
        assert ranges[-1][1] == num_tiles
        for r in range(WORLD_SIZE - 1):
            assert ranges[r][1] == ranges[r + 1][0]
        for s, e in ranges:
            assert e > s
            assert (e - s) * 128 <= MAX_LOCAL_TOKENS
    for rows in (6, 7):
        for cand in (False, True):
            payload = ubmem_payload_bytes(rows, cand)
            assert payload % 32 == 0
            assert payload < SLOT_BYTES
    for aic in SUPPORTED_AIC:
        g = CoreGrid(aic, 2 * aic)
        assert g.num_aiv % WORLD_SIZE == 0
        assert g.num_aiv >= 14


def test_bf16_order_key_neg_zero_and_monotonicity() -> None:
    vals = torch.tensor([-100.0, -1.0, -0.0078125, -0.0, 0.0, 0.0078125, 1.0, 100.0], dtype=torch.bfloat16)
    keys = bf16_to_order_key(vals).to(torch.int32)
    assert keys[3].item() == keys[4].item() == 0x8000
    assert keys[0] < keys[1] < keys[2] < keys[3] == keys[4] < keys[5] < keys[6] < keys[7]
    assert keys[0].item() > 0
