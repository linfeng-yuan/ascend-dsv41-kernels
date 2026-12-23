"""Resident MIX launch and tile-coverage tests, independent of the NPU runtime."""

import pytest

from dsv41_kernels._internal.core_grid import CoreGrid, select_grid


@pytest.mark.parametrize("aic", [28, 32, 36])
@pytest.mark.parametrize("rows", [5, 6])
def test_exact_work_coverage(aic, rows):
    grid = select_grid(aic, 2 * aic)
    assert grid == CoreGrid(aic, 2 * aic)
    for width, count, waves in (
        (grid.num_aic, 127, grid.vocab_waves),
        (grid.num_aiv, rows * 10, grid.vector_waves(rows)),
    ):
        work = [w * width + i for i in range(width) for w in range(waves) if w * width + i < count]
        assert sorted(work) == list(range(count))
        assert (waves - 1) * width < count <= waves * width
    assert rows * 8 <= grid.num_aiv


def test_requested_quota_enforced():
    assert select_grid(32, 64, CoreGrid(28, 56)) == CoreGrid(28, 56)
    assert select_grid(32, 56) == CoreGrid(28, 56)
    with pytest.raises(ValueError):
        CoreGrid(36, 64)
    with pytest.raises(ValueError):
        CoreGrid(30, 60)
    with pytest.raises(RuntimeError):
        select_grid(32, 64, CoreGrid(36, 72))
    with pytest.raises(RuntimeError):
        select_grid(28, 55)


@pytest.mark.parametrize("aic", [28, 32, 36])
def test_context_grid(aic):
    grid = CoreGrid(aic, aic * 2)
    assert 48 <= grid.context_blocks * 2 <= grid.num_aiv
    assert grid.context_blocks * grid.context_columns == 1536
    assert grid.context_columns % 16 == 0
    assert grid.context_columns * 640 * grid.context_l0b_depth <= 65536


@pytest.mark.parametrize("aic", [28, 32, 36])
def test_markov_writes_each_cache_column_once(aic):
    grid = CoreGrid(aic, 2 * aic)
    stripes = [lane + w * aic for lane in range(aic) for w in range(grid.markov_waves) if lane + w * aic < 32]
    assert sorted(stripes) == list(range(32))
    columns = []
    for stripe in stripes:
        start = stripe * 512 if stripe < 31 else 16160 - 512
        columns.extend(range(start + (224 if stripe == 31 else 0), start + 512))
    assert sorted(columns) == list(range(16160))


def test_fused_mla_uses_the_launch_layout():
    pytest.importorskip("torch")
    from dsv41_kernels.attention.qsmla_n8 import fused_mla_workspace_bytes

    for n in (28, 32, 36):
        grid = CoreGrid(n, 2 * n)
        assert fused_mla_workspace_bytes(6, False, grid) == (n * 65792, (n + 6) * 640 * 4)
        assert fused_mla_workspace_bytes(5, True, grid) == (n * 65792, (n + 5) * 256 * 4)
    assert fused_mla_workspace_bytes(6, False) == (32 * 65792, 38 * 640 * 4)
    assert fused_mla_workspace_bytes(5, True) == (32 * 65792, 37 * 256 * 4)
    with pytest.raises(ValueError):
        fused_mla_workspace_bytes(5, False)


@pytest.mark.parametrize("blocks", [56, 64, 72])
def test_collective_grid(blocks):
    from dsv41_kernels.comm import config as wire

    assert wire.large_ag_blocks(blocks) == blocks
    assert wire.large_ag_blocks(55) == 0
    workers = blocks // wire.WORLD_SIZE
    for cols in (32, 640, 768, 3200, 16160):
        chunks = cols // wire.LARGE_AG_DMA_ELEMENTS
        bounds = [i * chunks // workers * wire.LARGE_AG_DMA_ELEMENTS for i in range(workers + 1)]
        assert bounds[0] == 0 and bounds[-1] == cols
        assert max(b - a for a, b in zip(bounds, bounds[1:])) <= wire.LARGE_AG_MAX_AIV_COL_ELEMS


@pytest.mark.parametrize(
    ("cubes", "vectors", "expected"), [(30, 60, 28), (36, 56, 28), (36, 70, 32), (36, 72, 36), (27, 54, 27)]
)
def test_mla_metadata_observes_resident_grid(monkeypatch, cubes, vectors, expected):
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    from dsv41_kernels.attention import qsmla_n8

    limits = {"cube_core_num": cubes, "vector_core_num": vectors}
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(current_stream=lambda device: None, get_stream_limit=lambda stream: limits),
        raising=False,
    )
    assert qsmla_n8._get_cube_core_num() == expected
