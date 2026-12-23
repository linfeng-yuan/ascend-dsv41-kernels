"""Project the 6-row consumer, then run folded QSLI over L20 candidates."""
import torch

from .._internal.programs import device_program


@device_program
def compile_indexed(stride):
    if stride in (6, 32):
        from .._internal import ascendc

        aot = ascendc.program(f"qkv_prelude_idx_s{stride}")
        if aot is not None:
            return aot
    from .qkv_prelude import compile_qkv_prelude

    return compile_qkv_prelude(6, stride, False, indexed=True)


def project_indexed(args, stride, hidden, weights):
    query = hidden.new_empty((6, 2048), dtype=torch.uint8)
    scales = hidden.new_empty((6, 128), dtype=torch.uint8)
    head = hidden.new_empty((6, 32), dtype=torch.float32)
    compile_indexed(stride)(
        *args, hidden, *weights, hidden.new_empty((96, 32), dtype=torch.float32), query, scales, head
    )
    return args[17].view(6, 8, 512), query.view(6, 32, 64), scales.view(6, 32, 2, 2), head
