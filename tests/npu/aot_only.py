"""Run in a fresh interpreter to check package-local dispatch with the DSL unavailable."""

import sys

import torch
import torch_npu  # noqa: F401


def smoke():
    if "cannbotdsl" in sys.modules:
        raise AssertionError("Expected a fresh interpreter")
    sys.modules["cannbotdsl"] = None
    from dsv41_kernels.fused_layer.group_compose import compile_fused_decode_group, track_f_variants
    from dsv41_kernels.spec_decode import compile_mix_lmhead

    torch.npu.set_device(0)
    stream = torch.npu.current_stream()
    from dsv41_kernels._internal.core_grid import stream_grid

    grid = stream_grid(stream)
    for spec, name in track_f_variants().items():
        assert compile_fused_decode_group(spec).__name__ == f"dsv41_{name}_aic{grid.num_aic}_v1"
    for rows, aux, greedy in [
        (5, False, False),
        (6, False, False),
        (6, True, False),
        (6, False, True),
        (6, True, True),
    ]:
        fn = compile_mix_lmhead(rows, has_aux=aux, greedy=greedy)
        print(fn.__name__)
    fn = compile_mix_lmhead(5)

    def zeros(*shape, dtype=torch.bfloat16):
        return torch.zeros(shape, device=stream.device, dtype=dtype)

    x = zeros(5, 5120)
    post = zeros(5, 4, dtype=torch.float32)
    result = zeros(5, 16160).fill_(float("nan"))
    fn(
        x,
        zeros(5, 4, 5120),
        post,
        zeros(5, 4, 4, dtype=torch.float32),
        post,
        zeros(5120),
        1e-6,
        zeros(16384 * 5120),
        torch.empty_like(x),
        zeros(5 * 16 * 8, dtype=torch.float32),
        result,
    )
    stream.synchronize()
    assert torch.equal(result.cpu(), torch.zeros_like(result.cpu()))
    assert sys.modules["cannbotdsl"] is None
    print("Standalone AOT smoke passed")


if __name__ == "__main__":
    smoke()
