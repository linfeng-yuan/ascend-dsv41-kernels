"""Local package and 950DT resource checks. No eager driver initialization."""

from importlib import import_module
from importlib.util import find_spec

_PROBE_ERRORS = (ImportError, OSError, RuntimeError, ValueError, TypeError, AttributeError)


def _available(name: str) -> bool:
    try:
        return find_spec(name) is not None
    except _PROBE_ERRORS:
        return False


def probe(device: object) -> tuple[bool, bool, int, int, bool, str]:
    """Return package visibility, hardware quotas, eligibility and a diagnostic."""
    dsl = _available("cannbotdsl")
    triton = _available("triton")
    missing = [
        name
        for name, ok in (
            ("cannbotdsl", dsl),
            ("triton", triton),
            ("torch", _available("torch")),
            ("torch_npu", _available("torch_npu")),
        )
        if not ok
    ]
    if missing:
        return dsl, triton, 0, 0, False, "Missing runtime packages: " + ", ".join(missing)
    cube = vector = 0
    try:
        torch = import_module("torch")
        npu_extension = import_module("torch_npu")
        if not torch.npu.is_available():
            return dsl, triton, 0, 0, False, "No NPU is available"
        with torch.npu.device(device if device is not None else torch.npu.current_device()):
            name = torch.npu.get_device_name()
            props = torch.npu.get_device_properties(torch.npu.current_device())
            cube, vector = int(props.cube_core_num), int(props.vector_core_num)
            if not name.startswith("Ascend950") or "950PR" in name or (cube, vector) not in ((32, 64), (36, 72)):
                return (
                    dsl,
                    triton,
                    cube,
                    vector,
                    False,
                    f"Full TP8 requires 950DT 32/64 or 36/72, found {name} {cube}/{vector}",
                )
            version = npu_extension.utils.get_cann_version()
            if not version or str(version).split(".")[:2] != ["9", "3"]:
                return dsl, triton, cube, vector, False, f"Expected CANN 9.3, found {version or 'unknown version'}"
            import_module("triton.language")
            quota = torch.npu.get_stream_limit(torch.npu.current_stream())
            if quota["cube_core_num"] < cube or quota["vector_core_num"] < vector:
                return dsl, triton, cube, vector, False, "Insufficient stream core quota for resident grid barriers"
    except _PROBE_ERRORS as exc:
        return dsl, triton, cube, vector, False, f"NPU probe failed: {exc}"
    return dsl, triton, cube, vector, True, "Ascend 950DT with CANN 9.3 and full core quota"
