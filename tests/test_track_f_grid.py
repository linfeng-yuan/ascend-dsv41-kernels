"""Logical owners are independent of resident workers in the Track F fused group."""

import pytest

from dsv41_kernels import CoreGrid
from dsv41_kernels._internal.core_grid import TRACK_OWNERS


@pytest.mark.parametrize("n", [28, 32, 36])
def test_track_f_resident_partition(n):
    g = CoreGrid(n, 2 * n)
    work = [i for core in range(n) for i in range(core, TRACK_OWNERS, n)]
    assert sorted(work) == list(range(32))
    assert len(work) * 160 == 5120
    assert len(work) * 128 == 4096
    assert len(work) * 32 == 1024
    assert len(work) * 112 == 2 * (1280 + 512)
    assert {(i // 4, i % 4) for i in work} == {(s, c) for s in range(8) for c in range(4)}
    peers = {c: g.epoch_owner + 1 - c for c in range(g.epoch_owner - 6, g.epoch_owner + 1)}
    assert set(peers.values()) == set(range(1, 8))
    assert g.epoch_owner < n
    assert {r ^ i for i in peers.values() for r in [5]} == set(range(8)) - {5}
    sink = list(range(g.sink_start, g.sink_start + 6, 2))
    assert sink[-1] < min(2 * TRACK_OWNERS, g.num_aiv)
    assert all(i % 2 and i // 2 not in peers and i >= 36 for i in sink)
    assert 36 <= g.dedup_lane < g.num_aiv
    assert g.w4b_push_lanes == 20 and g.num_aiv >= g.w4b_peer_start + 7
    assert g.w4b_epoch_lane == 40 and g.w4b_sink_start == 41 and g.w4b_peer_start == 44
    for experts in range(1, 37):
        for m in range(1, experts + 1):
            rem = m * 6 % TRACK_OWNERS
            parts = 3 if rem <= 10 else 2 if rem <= 16 else 1
            jobs = [k for c in range(n) for k in range(c, rem * parts, n)]
            assert sorted(jobs) == list(range(rem * parts))


@pytest.mark.parametrize("n", [28, 32, 36])
def test_down_partitions_and_release(n):
    grid = CoreGrid(n, n * 2)
    written = []
    for worker in range(n):
        jobs = list(range(worker, 2 * TRACK_OWNERS, n))
        assert 1 <= len(jobs) <= (2 * TRACK_OWNERS + n - 1) // n
        releases = [job for job in jobs if grid.down_release_begin <= job < grid.down_release_begin + n]
        assert len(releases) == 1
        assert all(job <= releases[0] for job in jobs if job < TRACK_OWNERS)
        for job in jobs:
            assert job % 4 == worker % 4
            written.append((job // 4, job % 4))
    assert sorted(written) == [(col, split) for col in range(16) for split in range(4)]
    for rows in (5, 6):
        epilogue = [job for lane in range(grid.num_aiv) for job in range(lane, rows * 10, grid.num_aiv)]
        assert sorted(epilogue) == list(range(rows * 10))
