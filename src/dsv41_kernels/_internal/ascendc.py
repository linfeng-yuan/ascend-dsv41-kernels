"""Optional, package-local AscendC library. No driver or DSL import on package import."""

import ctypes
import json
from functools import cache
from pathlib import Path

from .core_grid import CoreGrid, stream_grid
from .programs import device_program

_LIBRARY = Path(__file__).resolve().parents[1] / "libdsv41_ascendc_aot.so"
_SCALARS = {"int64_t": ctypes.c_int64, "int32_t": ctypes.c_int32, "float": ctypes.c_float}


@cache
def _library():
    # Missing library is an installation choice. Broken libraries and missing symbols must surface.
    return ctypes.CDLL(str(_LIBRARY)) if _LIBRARY.is_file() else None


def _match(actual, pattern):
    return all(x == y if y is not None else x > 0 for x, y in zip(actual, pattern, strict=True))


@device_program
def program(name: str, grid: CoreGrid):
    """Bind the exact flattened host signature emitted by ascendc/standalone.py."""
    lib = _library()
    if lib is None:
        return None
    import torch

    symbol = f"dsv41_{name}_aic{grid.num_aic}_v1"
    abi = getattr(lib, symbol + "_abi")
    abi.argtypes, abi.restype = [], ctypes.c_char_p
    fn = getattr(lib, symbol)
    params = []
    layout = []
    dtypes = {
        "bf16": torch.bfloat16,
        "f32": torch.float32,
        "ui8": torch.uint8,
        "f8E4M3FN": torch.float8_e4m3fn,
        "i32": torch.int32,
        "i64": torch.int64,
    }
    for field in json.loads(abi()):
        if isinstance(field, str):
            params.append(_SCALARS[field])
            layout.append(None)
        else:
            dtype, shape, stride = field
            dims = tuple(i for i, item in enumerate(shape) if item is None)
            steps = tuple(i for i, item in enumerate(stride) if item is None)
            layout.append((dtypes[dtype], tuple(shape), tuple(stride), dims, steps))
            params.append(ctypes.c_void_p)
            params.extend([ctypes.c_int64] * (len(dims) + len(steps)))
    fn.argtypes = [*params, ctypes.c_void_p]
    fn.restype = None

    def launch(*args):
        stream = torch.npu.current_stream()
        stream_grid(stream, grid)
        device = stream.device
        flat = []
        for index, (arg, spec) in enumerate(zip(args, layout, strict=True)):
            if spec is None:
                flat.append(arg)
                continue
            dtype, shape, stride, dims, steps = spec
            if arg.device != device or arg.dtype != dtype or arg.ndim != len(shape):
                raise ValueError(f"{symbol} argument {index} requires {dtype} {shape} on {device}")
            if not dims and not steps:
                valid = arg.shape == shape and arg.stride() == stride
            else:
                valid = _match(arg.shape, shape) and _match(arg.stride(), stride)
            if not valid:
                raise ValueError(
                    f"{symbol} argument {index} expected {shape} stride {stride}, got {arg.shape} {arg.stride()}"
                )
            flat.append(arg.data_ptr())
            for i in dims:
                flat.append(arg.size(i))
            for i in steps:
                flat.append(arg.stride(i))
        fn(*flat, stream.npu_stream)

    launch.__name__ = symbol
    return launch
