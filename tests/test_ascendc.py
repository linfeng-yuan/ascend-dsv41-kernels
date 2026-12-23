"""Exercise the checked-in ABI and the ctypes dispatch without a driver."""

import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from dsv41_kernels import CoreGrid
from dsv41_kernels._internal import ascendc

UNITS = Path(__file__).parents[1] / "ascendc" / "generated"


def test_standalone_units():
    from ascendc.standalone import public_header

    files = sorted(UNITS.glob("*.asc"))
    assert len(files) >= 156
    for path in files:
        code = path.read_text(encoding="utf-8")
        assert "__cannbotdsl_frame" not in code and "CannBotHost" not in code
        assert not re.search(r"#include .*cannbot", code, re.IGNORECASE)
        assert code.count("<<<") == 1
        syms = re.findall(r'extern "C" __attribute__\(\(visibility\("default"\)\)\) void (dsv41_\w+_v1)\(', code)
        assert len(syms) == 1, path.name
        symbol = syms[0]
        assert f"{symbol}_kernel<<<" in code
        signature = re.search(rf'{symbol}_abi\(\).*return R"\((.+)\)";', code)
        assert signature and isinstance(json.loads(signature[1]), list)
    units = (p.read_text(encoding="utf-8") for p in files)
    assert (UNITS.parent / "dsv41_ascendc_aot.h").read_text(encoding="utf-8") == public_header(units)


def test_abi_forwards_live_stream_and_noncontiguous_metadata(monkeypatch):
    current = NS(device="npu:1", npu_stream=300)
    quota = {"cube_core_num": 32, "vector_core_num": 64}
    npu = NS(current_stream=lambda: current, get_stream_limit=lambda stream: quota)
    torch = NS(
        npu=npu, bfloat16=1, float16=11, float32=2, uint8=3, uint16=12, int16=13,
        float8_e4m3fn=4, int32=5, int64=6, bool=14,
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    symbol = "dsv41_test_aic32_v1"
    lib = Mock()
    abi = [["ui8", [None, 1, None], [None, None, 1]], "float", "int64_t"]
    getattr(lib, symbol + "_abi").return_value = json.dumps(abi).encode()
    monkeypatch.setattr(ascendc, "_library", lambda: lib)
    launch = ascendc.program.__wrapped__("test", CoreGrid(32, 64))
    tensor = Mock(device=current.device, dtype=torch.uint8, ndim=3, shape=(6, 1, 128))
    tensor.size.side_effect = lambda i: tensor.shape[i]
    tensor.stride.side_effect = lambda *i: (256, 128, 1)[i[0]] if i else (256, 128, 1)
    tensor.data_ptr.return_value = 0x100000010
    current.npu_stream = 0x100000123
    launch(tensor, 0.5, 0x200000456)
    getattr(lib, symbol).assert_called_once_with(0x100000010, 6, 128, 256, 128, 0.5, 0x200000456, 0x100000123)
    tensor.shape = (6, 2, 128)
    with pytest.raises(ValueError):
        launch(tensor, 0.5, 0)
    quota["cube_core_num"] = 28
    with pytest.raises(RuntimeError):
        launch(tensor, 0.5, 0)
    assert getattr(lib, symbol).call_count == 1


@pytest.mark.parametrize("n", [28, 32, 36])
def test_track_f_only_dispatches_exact_spec(monkeypatch, n):
    from dataclasses import replace

    torch = pytest.importorskip("torch")
    from dsv41_kernels.fused_layer import group_compose as group

    monkeypatch.setattr(torch, "npu", NS(current_stream=lambda: None), raising=False)
    monkeypatch.setattr(group, "stream_grid", lambda stream, requested: requested or CoreGrid(n, n * 2))
    monkeypatch.setattr(group, "program", lambda name, grid: (name, grid))
    monkeypatch.setattr(group, "_compile_group_dsl", lambda spec: "dsl")
    for spec, name in group.track_f_variants().items():
        if spec.inline_c1_consumer and n != 32:
            with pytest.raises(ValueError):
                group.compile_fused_decode_group(spec)
            continue
        assert group.compile_fused_decode_group(spec) == (name, CoreGrid(n, 2 * n))
        if n == 32:
            assert group.compile_fused_decode_group(replace(spec, qkv_preload_chunks=4)) == "dsl"
            layer = replace(spec.layer_spec, poll_pause_cycles=16)
            assert group.compile_fused_decode_group(replace(spec, layer_spec=layer)) == "dsl"
        else:
            with pytest.raises(ValueError):
                group.compile_fused_decode_group(replace(spec, qkv_preload_chunks=4))


@pytest.mark.parametrize("variant", ["head", "tail", "draft"])
def test_track_f_sync_sites(variant):
    """Check the static synchronization inventory independently of device execution."""
    from collections import Counter

    def inventory(suffix):
        source = (UNITS / f"track_f_{variant}{suffix}.asc").read_text(encoding="utf-8")
        return Counter(
            line.strip()
            for line in source.splitlines()
            if "ffts_cross_core_sync(" in line or "asc_sync_block_wait(" in line
        )

    assert inventory("")
    assert inventory("_aic28") == inventory("_aic36")
