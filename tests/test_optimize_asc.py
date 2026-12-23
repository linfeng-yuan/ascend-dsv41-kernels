"""Unit tests for the standalone AscendC C++ microarchitecture optimizer (ascendc/optimize_asc.py)."""

from __future__ import annotations

import pathlib
import sys
import tarfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ascendc"))

import optimize_asc  # noqa: E402

GENERATED = ROOT / "ascendc" / "generated"
GRID24_TAR = ROOT / "dist" / "rsi-r2-grid" / "rsi-r2-grid-source.tar.gz"


def test_track_f_generated_units_are_optimized_and_idempotent():
    track_f_files = sorted(GENERATED.glob("track_f_*.asc"))
    assert len(track_f_files) == 10
    for path in track_f_files:
        src = path.read_text(encoding="utf-8")
        assert "__builtin_ctz" in src, path.name
        assert "mem_dsb_t::DSB_DDR" in src, path.name
        assert 'extern "C" __attribute__((visibility("default")))' in src, path.name
        # Already-optimized sources must be strictly idempotent under re-running
        opt, rep = optimize_asc.optimize_source(src)
        assert opt == src, path.name
        assert rep["dedup_vf_removed"] == 0, path.name
        assert rep["cleared_unroll_warns"] == 0, path.name
        assert rep["ubmem_grp1"] == 0, path.name
        assert rep["ubmem_grp2"] == 0, path.name
        assert rep["g1_mte2_v"] == 0, path.name
        assert rep["g2_mte2_v"] == 0, path.name


def test_mix_generated_units_are_clean_and_idempotent():
    mix_files = sorted(GENERATED.glob("mix_*_aic*.asc"))
    assert len(mix_files) == 15
    for path in mix_files:
        src = path.read_text(encoding="utf-8")
        assert 'extern "C" __attribute__((visibility("default")))' in src, path.name
        opt, rep = optimize_asc.optimize_source(src)
        assert opt == src, path.name
        assert rep["cleared_unroll_warns"] == 0, path.name
        assert rep["ubmem_grp1"] == 0, path.name
        assert rep["ubmem_grp2"] == 0, path.name


def test_raw_unroll_warning_clearing():
    sample = (
        "__simd_vf__ inline void vf_dummy()\n"
        "{\n"
        "  #pragma unroll 4\n"
        "  for (int32_t i = 0; i < 8; i = (int32_t)((uint32_t)i + (uint32_t)1)) {\n"
        "  }\n"
        "}\n"
    )
    opt1, rep1 = optimize_asc.optimize_source(sample)
    assert rep1["cleared_unroll_warns"] == 1
    assert "#pragma unroll 1" in opt1
    opt2, rep2 = optimize_asc.optimize_source(opt1)
    assert opt2 == opt1
    assert rep2["cleared_unroll_warns"] == 0


def test_grid24_archive_all_units_if_present():
    if not GRID24_TAR.is_file():
        return
    with tarfile.open(GRID24_TAR, "r:gz") as tf:
        asc_members = [m for m in tf.getmembers() if m.name.endswith(".asc")]
        assert len(asc_members) == 24
        track_f_count = 0
        for member in asc_members:
            raw = tf.extractfile(member).read().decode("utf-8")
            opt1, rep1 = optimize_asc.optimize_source(raw)
            opt2, _ = optimize_asc.optimize_source(opt1)
            assert opt2 == opt1
            if "track_f_" in member.name:
                track_f_count += 1
                assert rep1["ubmem_grp1"] == 1, member.name
                assert rep1["ubmem_grp2"] == 1, member.name
                assert rep1["g1_mte2_v"] == 1, member.name
                assert rep1["g2_mte2_v"] == 1, member.name
        assert track_f_count == 9
