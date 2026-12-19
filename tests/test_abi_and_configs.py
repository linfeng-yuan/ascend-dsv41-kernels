"""CPU checks for ABI, protocol layout, ordering and ownership. No NPU initialization."""

import contextlib
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
from types import SimpleNamespace as NS

import pytest

import dsv41_kernels as kernels
from dsv41_kernels._internal import capabilities, sync_contract
from dsv41_kernels._internal.programs import device_program
from dsv41_kernels._internal.scratch import ScratchPool
from dsv41_kernels.attention.config import AttentionKernelConfig
from dsv41_kernels.comm import UbMemConfig, UbMemWindowContext, order_ubmem_after, wait_for_ubmem_producer
from dsv41_kernels.comm import config as wire
from dsv41_kernels.comm.ubmem_runtime import _NARROW_SHAPES, _can_gather_2d, _find_layer
from dsv41_kernels.moe.config import FP4MoEConfig


def test_abi_without_device(monkeypatch):
    monkeypatch.setattr(capabilities, "_available", lambda _: False)
    status = kernels.check_compatibility()
    assert kernels.CHAMPION_BASELINE == "ba7e58d"
    assert status.abi_version == kernels.ABI_VERSION == "1.0"
    assert status.package_version == kernels.__version__ == "0.1.0"
    assert not status.eligible_950dt_tp8 and "torch_npu" in status.reason
    with pytest.raises(FrozenInstanceError):
        status.reason = "mutated"


@pytest.mark.parametrize(
    ("name", "cube", "vector", "version", "quota", "eligible"),
    [
        ("Ascend950DT", 32, 64, "9.3.0", 64, True),
        ("Ascend950PR", 32, 64, "9.3.0", 64, False),
        ("Ascend950DT", 32, 64, "9.3.0", 40, False),
        ("Ascend950DT", 32, 64, "9.2.0", 64, False),
        ("Ascend950DT", 32, 60, "9.3.0", 64, False),
        ("Ascend910B", 32, 64, "9.3.0", 64, False),
    ],
)
def test_capability_gate(monkeypatch, name, cube, vector, version, quota, eligible):
    props = NS(cube_core_num=cube, vector_core_num=vector)
    npu = NS(
        is_available=lambda: True,
        device=contextlib.nullcontext,
        current_device=lambda: 0,
        get_device_properties=lambda _: props,
        get_device_name=lambda: name,
    )
    packages = {
        "torch": NS(npu=npu),
        "torch_npu": NS(utils=NS(get_cann_version=lambda: version)),
        "triton.language": NS(),
        "cannbotdsl": NS(get_platform_info=lambda: NS(cube_core_num=cube, vector_core_num=quota)),
    }
    monkeypatch.setattr(capabilities, "_available", lambda _: True)
    monkeypatch.setattr(capabilities, "import_module", packages.__getitem__)
    report = kernels.check_compatibility(0)
    assert report.eligible_950dt_tp8 is eligible
    assert (report.cube_cores, report.vector_cores) == (cube, vector)
    assert report.reason


def test_immutable_configs():
    config = UbMemConfig()
    assert config.world_size == config.num_slots == config.poll_pause_cycles == 8
    assert config.enable_large_ag_2d and config.enable_engram_ag_2d and config.enable_zb_ag
    assert UbMemConfig(poll_pause_cycles=0).poll_pause_cycles == 0
    assert AttentionKernelConfig().replicated_qkv_projection and FP4MoEConfig().slices == 4
    for obj, key in (
        (config, "world_size"),
        (AttentionKernelConfig(), "batch_consistency"),
        (FP4MoEConfig(), "tsplit"),
    ):
        assert not hasattr(obj, "__dict__")
        with pytest.raises(FrozenInstanceError):
            setattr(obj, key, None)


@pytest.mark.parametrize(
    "bad",
    [
        {"world_size": 4},
        {"num_slots": 7},
        {"world_size": 8.0},
        {"poll_pause_cycles": -1},
        {"poll_pause_cycles": 2**31},
        {"poll_pause_cycles": False},
        {"enable_zb_ag": 1},
    ],
)
def test_invalid_protocol_configs(bad):
    with pytest.raises((TypeError, ValueError)):
        UbMemConfig(**bad)


def test_invalid_compile_parameters():
    with pytest.raises(ValueError):
        AttentionKernelConfig(score_ring_depth=0)
    with pytest.raises(ValueError):
        FP4MoEConfig(slices=0)


def test_flag_id_registry():
    s = sync_contract
    assert tuple(range(16)) == s.FLAG_IDS
    assert s.STAGE_FLAGS == {
        "front": (8, 9, 10),
        "mla": (9, 10),
        "w4a": (0, 1, 2, 4, 5, 6, 8, 9, 10, 11),
        "fp4": (0, 1, 3, 4, 5, 11, 12),
        "w4b": (3, 4, 5, 7, 11),
        "fp4_standalone": (1, 2, 5, 6, 7, 8, 9, 10, 11, 14, 15),
        "w4b_standalone": (12, 13),
        "consumer_standalone": (5,),
        "compress_standalone": (10,),
        "source_standalone": (12, 13, 14),
        "mxfp8_standalone": (8,),
        "mhc_standalone": (0,),
        "hc_standalone": (0, 1),
        "draft_context_standalone": (7, 8),
        "markov_standalone": (2, 3, 4),
        "lmhead_greedy_standalone": (0, 1, 2, 3),
    }
    for ids in s.STAGE_FLAGS.values():
        assert len(set(ids)) == len(ids)
        assert set(ids) <= set(s.FLAG_IDS)
    assert s.FRONT_MLA_ARRIVE == s.MLA_FRONT_ARRIVE
    assert s.W4A_N1_META == s.W4A_S5_A
    assert s.FP4_GATE_LOGITS == 8 and s.W4B_STANDALONE_C2V == 12
    assert s.STAGE_FLAGS["draft_context_standalone"] == (s.DRAFT_CTX_FC_DONE, s.DRAFT_CTX_QUANT_READY)
    assert s.STAGE_FLAGS["markov_standalone"] == (s.MARKOV_EMB_READY, s.MARKOV_REDUCE_SYNC, s.MARKOV_NEXT_SYNC)
    assert s.STAGE_FLAGS["lmhead_greedy_standalone"] == s.LMHEAD_GREEDY_STRIPES
    with pytest.raises(TypeError):
        s.STAGE_FLAGS["mla"] = ()


def test_wire_regions_do_not_overlap():
    assert (wire.EPOCH_OFFSET, wire.ARRIVE_OFFSET, wire.DONE_OFFSET, wire.DATA_OFFSET) == (64, 512, 4608, 8704)
    assert wire.SLOT_BYTES == 524288 and wire.WINDOW_BYTES == 4203008
    assert [wire.slot_index(n) for n in range(24)] == list(range(8)) * 3
    end = wire.TAGGED_GATHER_BASE
    assert end == 16384 and _NARROW_SHAPES[0] == (6, 640)
    for rows, cols in _NARROW_SHAPES:
        assert end % 512 == 0
        end += 4096 + 2 * 8 * rows * cols * 4
    assert end <= wire.GREEDY_INBOX_OFFSET
    assert wire.GREEDY_INBOX_OFFSET + 20480 <= wire.VERIFY_INBOX_OFFSET
    assert wire.VERIFY_INBOX_OFFSET + 12288 <= wire.WINDOW_BYTES


@pytest.mark.parametrize(
    ("limit", "workers", "split"),
    [
        (wire.MAX_NUMEL, wire.AIV_BLOCKS, wire.slice_bounds),
        (wire.MAX_GATHER_LOCAL_NUMEL, wire.GATHER_AIVS_PER_PEER, wire.gather_slice_bounds),
    ],
)
def test_dma_coverage(limit, workers, split):
    for size in (16, 112, 5120, limit - 16, limit):
        end = 0
        for worker in range(workers):
            start, stop = split(size, worker)
            assert end == start <= stop and stop % wire.DMA_ELEMENTS == 0
            end = stop
        assert end == size


def test_gather_selection():
    for shape in (*_NARROW_SHAPES, (5, 16160), (6, 16160)):
        assert _can_gather_2d(*shape, UbMemConfig())
    for shape in ((0, 32), (6, 641), (12, 3200), (6, 16192), (9, 768)):
        assert not _can_gather_2d(*shape, UbMemConfig())
    assert not _can_gather_2d(6, 16160, UbMemConfig(enable_large_ag_2d=False))
    assert not _can_gather_2d(12, 768, UbMemConfig(enable_large_ag_2d=False))
    assert _can_gather_2d(6, 3200, UbMemConfig(enable_large_ag_2d=False))
    assert not _can_gather_2d(6, 3200, UbMemConfig(enable_large_ag_2d=False, enable_engram_ag_2d=False))


def test_public_collective_eligibility(monkeypatch):
    """Metadata checks must cover both gather paths without consuming stream dependencies."""
    device = NS(type="npu", index=0)
    quota = NS(vector_core_num=64)
    npu = NS(current_device=lambda: 0)
    torch = NS(npu=npu, bfloat16="bf16", float16="f16", float32="f32", int16="i16", int32="i32", int64="i64")
    monkeypatch.setitem(sys.modules, "torch", torch)
    ctx = object.__new__(UbMemWindowContext)
    ctx._closed = False
    ctx._device = device
    ctx._platform_info = lambda: quota
    ctx.config = UbMemConfig()
    tensor = NS(device=device, dtype=torch.bfloat16, ndim=2, shape=(6, 640), is_contiguous=lambda: True)
    tensor.numel = lambda: tensor.shape[0] * tensor.shape[1]
    tensor.element_size = lambda: 2
    with order_ubmem_after(object()):
        assert kernels.comm.is_eligible(tensor, 8) and kernels.comm.is_all_gather_eligible(tensor, 8)
        assert ctx.can_all_reduce(tensor) and ctx.can_all_gather(tensor, 0)
        assert not ctx.can_all_gather(tensor, -3) and not ctx.can_all_gather(tensor, 2)
        tensor.shape = (6, 16160)
        assert not ctx.can_all_reduce(tensor) and not ctx.can_all_gather(tensor, 0)
        assert ctx.can_all_gather(tensor, -1) and ctx.can_all_gather(tensor, 1)
        ctx.config = UbMemConfig(enable_large_ag_2d=False)
        assert not ctx.can_all_gather(tensor, 1)
        ctx.config = UbMemConfig()
        quota.vector_core_num = 40
        assert not ctx.can_all_gather(tensor, 1)
        tensor.shape = (6, 640)
        assert ctx.can_all_gather(tensor, 1)
        quota.vector_core_num = 39
        assert not ctx.can_all_reduce(tensor) and not ctx.can_all_gather(tensor)
        quota.vector_core_num = 64
        npu.current_device = lambda: 1
        assert not ctx.can_all_reduce(tensor) and not ctx.can_all_gather(tensor)
        npu.current_device = lambda: 0
        ctx._closed = True
        assert not ctx.can_all_reduce(tensor) and not ctx.can_all_gather(tensor)


def test_link_requires_every_peer():
    per_peer = NS(get_layers=lambda: [2, 1], get_peer_protocols=lambda layer, p: ["ub"] if layer == 2 or p == 0 else [])
    assert _find_layer(per_peer, [0, 3], "ub") == 2
    assert _find_layer(per_peer, [0, 3], "pcie") is None
    legacy = NS(
        get_layers=lambda: [4],
        get_protocols=lambda _: ["ub"],
        get_rank_id=lambda: 0,
        check_reachable=lambda rank, peer, layer, protocol: peer == 1,
    )
    assert _find_layer(legacy, [1], "ub") == 4
    assert _find_layer(legacy, [1, 2], "ub") is None


def test_no_pending_dependency_without_runtime(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    wait_for_ubmem_producer()


def test_single_consumption_and_nested_stream_scope(monkeypatch):
    seen = []
    stream = NS(wait_stream=seen.append)
    monkeypatch.setitem(sys.modules, "torch", NS(npu=NS(current_stream=lambda: stream)))
    with order_ubmem_after("outer"):
        with order_ubmem_after("inner"):
            wait_for_ubmem_producer()
            wait_for_ubmem_producer()
        wait_for_ubmem_producer()
    with pytest.raises(RuntimeError), order_ubmem_after("cancelled"):
        raise RuntimeError
    wait_for_ubmem_producer()
    assert seen == ["inner", "outer"]


def test_registry_lifetime():
    pool = ScratchPool()

    def get(device=0, stream=1, capture=None):
        return pool.get_or_create(("weights", 6), object, device=device, stream=stream, capture=capture)

    eager = get()
    assert eager is get()
    full, short = get(capture="full"), get(capture="short")
    assert len({eager, full, short, get(stream=2), get(device=1)}) == 5
    with ThreadPoolExecutor(max_workers=4) as workers:
        results = list(workers.map(lambda _: get(capture="new"), range(50)))
    assert all(x is results[0] for x in results)
    pool.release("short")
    assert short is not get(capture="short") and full is get(capture="full") and eager is get()
    pool.clear()
    assert eager is not get()


def test_program_cache_does_not_compile_during_capture(monkeypatch):
    state = NS(device=0, capture=False)
    npu = NS(current_device=lambda: state.device, is_current_stream_capturing=lambda: state.capture)
    monkeypatch.setitem(sys.modules, "torch", NS(npu=npu))

    @device_program
    def compile_rows(rows):
        return object()

    first = compile_rows(6)
    state.capture = True
    assert compile_rows(6) is first
    with pytest.raises(RuntimeError, match="Warm up"):
        compile_rows(5)
    state.device = 1
    with pytest.raises(RuntimeError, match="Warm up"):
        compile_rows(6)
    state.capture = False
    assert compile_rows(6) is not first


def test_closed_window_is_not_reused():
    ctx = object.__new__(UbMemWindowContext)
    ctx._closed = True
    ctx.close()
    with pytest.raises(RuntimeError, match="closed"):
        _ = ctx.window
    with pytest.raises(RuntimeError, match="live"):
        ctx.private_window()
