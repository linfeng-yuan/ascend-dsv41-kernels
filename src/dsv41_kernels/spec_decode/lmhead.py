# SPDX-License-Identifier: Apache-2.0
"""DSV4.1 BF16 vocabulary shard. Optionally publish directly to the TP8 window."""

import torch

from .._internal.checks import check_device, check_tensor
from .._internal.core_grid import VOCAB_TILES, CoreGrid, stream_grid
from .._internal.programs import device_program
from ..comm import UbMemWindowContext


def pack_lmhead(weight: torch.Tensor) -> torch.Tensor:
    """Pack a contiguous BF16 [16160,5120] ND shard once, before capture."""
    check_tensor(weight, (16160, 5120), torch.bfloat16)
    if weight.device.type == "npu" and torch.npu.is_current_stream_capturing():
        raise RuntimeError("Prepare LMHead weight before capture")
    # 128 tiles of 128 columns, the last two contain 32 and 0 real columns.
    # [N-tile, K-chunk, K1, N-rows, K0] puts each 64 KiB NZ transfer in one span.
    tmp = weight.new_zeros((16384, 5120))
    tmp[:16160].copy_(weight)
    return tmp.view(128, 128, 20, 16, 16).permute(0, 2, 3, 1, 4).contiguous().view(-1)


@device_program
def _compile(rows, grid: CoreGrid, *, publish=False, pause=8):
    import cannbotdsl as d
    from cannbotdsl import Buffer, MemLoc, Tensor, copy_options, get_block_idx, host, kernel, mem_copy
    from cannbotdsl import dtypes as dt
    from cannbotdsl.ops.cube import set_mmad_direction
    from cannbotdsl.ops.matmul import matmul
    from cannbotdsl.ring_buffer import RingBuffer
    from cannbotdsl.tensor import from_tensor, make_layout, tile_slice

    if publish:
        from cannbotdsl import scalar

        from ..comm.config import DATA_OFFSET, SLOT_BYTES, WINDOW_BYTES, slot_index
        from ..comm.ubmem_dsl import _counter, _large_ag_2d_kernel

    # Match the original AG's nonallocating window stores for remote readers.
    num_aic, num_aiv = grid.num_aic, grid.num_aiv
    store_policy = 4 if publish else 0

    @kernel
    def _r18_vocab32(x: Tensor, w: Tensor, dst: Tensor):
        offset = dt.int64(0)
        if d.const_expr(publish):
            # The previous collective acquired this slot. Read the epoch on
            # device for every replay, never from the graph capture on CPU.
            slot = slot_index(dt.int64(scalar.load_bypass(_counter(dst).ptr(0))))
            offset = DATA_OFFSET + slot * SLOT_BYTES
        out = from_tensor(dst, dt.bfloat16, make_layout((rows, 16160)), offset=offset)
        core = dt.int64(get_block_idx())
        set_mmad_direction("n")
        a = Buffer(MemLoc.L1, dt.bfloat16, make_layout((16, 5120)))
        b = RingBuffer(MemLoc.L1, dt.bfloat16, make_layout((128, 256)), depth=5)
        ax = RingBuffer(MemLoc.L0A, dt.bfloat16, make_layout((16, 128)), depth=2)
        bx = RingBuffer(MemLoc.L0B, dt.bfloat16, make_layout((128, 128)), depth=2)
        acc = Buffer(MemLoc.L0C, dt.float32, make_layout((16, 128)))
        mem_copy(a[:rows, None], x)
        for tile in d.range(core, VOCAB_TILES, num_aic):
            col = tile * 128
            y = from_tensor(acc, dt.float32, make_layout((16, 128)))
            for p in d.range(20):
                block = tile * 20 + p
                src = from_tensor(w, dt.bfloat16, make_layout((32768,)), offset=block * 65536, data_format="nd")
                mem_copy(
                    from_tensor(b.next_write(), dt.bfloat16, make_layout((32768,)), data_format="nd"),
                    src,
                    options=copy_options(l2_cache_ctl=4),
                )
                weight = b.next_read()
                for j in d.range(2, unroll=2):
                    i = p * 2 + j
                    left, right = ax.next_write(), bx.next_write()
                    mem_copy(left, tile_slice(a, (16, 128), (0, i)))
                    mem_copy(right, tile_slice(weight, (128, 128), (0, j)))
                    y = matmul(y, left, right, init=(i == 0), unit_flag=dt.int32(3 if i == 39 else 2))
            if col + 128 <= 16160:
                mem_copy(
                    out[:rows, col : col + 128],
                    y[:rows, None],
                    options=copy_options(unit_flag=3, l2_cache_ctl=store_policy),
                )
            else:
                if col < 16160:
                    mem_copy(
                        out[:rows, col : col + 32],
                        y[:rows, :32],
                        options=copy_options(unit_flag=3, l2_cache_ctl=store_policy),
                    )

    if publish:

        @host
        def project_pull(x: Tensor, w: Tensor, window: Tensor, out: Tensor, rank: dt.uint64):
            _r18_vocab32[num_aic](x, w, window)
            # The first argument is unused for a prepublished shard.
            _large_ag_2d_kernel[num_aiv](
                window, out, window, rank, dt.int64(rows), dt.int64(16160), False, True, pause, num_aiv
            )

        return d.compile(
            project_pull,
            d.TensorSpec((rows, 5120), dt.bfloat16),
            d.TensorSpec((16384 * 5120,), dt.bfloat16),
            d.TensorSpec((WINDOW_BYTES,), dt.uint8),
            d.TensorSpec((rows * 129280,), dt.bfloat16),
            dt.uint64,
        )

    @host
    def project(x: Tensor, w: Tensor, out: Tensor):
        _r18_vocab32[num_aic](x, w, out)

    return d.compile(
        project,
        d.TensorSpec((rows, 5120), dt.bfloat16),
        d.TensorSpec((16384 * 5120,), dt.bfloat16),
        d.TensorSpec((rows, 16160), dt.bfloat16),
    )


def pack_draft_mxfp8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Make an independent MXFP8 NZ draft projection and E8M0 scale tensor."""
    import torch_npu

    check_device(weight)
    check_tensor(weight, (16160, 5120), torch.bfloat16)
    if torch.npu.is_current_stream_capturing():
        raise RuntimeError("Pack MXFP8 draft weights before capture")
    quant, scales = torch_npu.npu_dynamic_mx_quant(weight, dst_type=torch.float8_e4m3fn, scale_alg=1)
    nz = torch_npu.npu_format_cast(quant.T.contiguous(), 29, customize_dtype=torch.float8_e4m3fn)
    return nz, scales.transpose(0, 1).contiguous()


def run_tp8_lmhead(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    ubmem_ctx: UbMemWindowContext | None = None,
    scales: torch.Tensor | None = None,
    greedy: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Project contiguous BF16 [5 or 6,5120] using prepacked per-rank weights.

    A context publishes BF16 shards directly and returns 129280 columns.
    With no context, return 16160 local columns and optionally [1,96] FP32
    greedy statistics. Draft MXFP8 uses the two tensors from pack_draft_mxfp8.
    """
    check_device(x, weight, scales)
    if x.ndim != 2 or x.shape[0] not in (5, 6):
        raise ValueError("LMHead accepts five draft rows or six target rows")
    rows = x.shape[0]
    check_tensor(x, (rows, 5120), torch.bfloat16)
    if greedy and (ubmem_ctx is not None or rows != 6 or scales is not None):
        raise ValueError("Greedy fusion requires six local BF16 rows")
    if scales is not None:
        import torch_npu

        if ubmem_ctx is not None:
            raise ValueError("MXFP8 returns a local draft shard")
        check_tensor(weight, (5120, 16160), torch.float8_e4m3fn, contiguous=False)
        check_tensor(scales, (80, 16160, 2))
        q, sf = torch_npu.npu_dynamic_mx_quant(x, dst_type=torch.float8_e4m3fn, scale_alg=1)
        return torch_npu.npu_quant_matmul(
            q,
            weight,
            scales,
            scale_dtype=torch_npu.float8_e8m0fnu,
            pertoken_scale=sf,
            pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
            output_dtype=torch.bfloat16,
            group_sizes=[1, 1, 32],
        ), None
    check_tensor(weight, (16384 * 5120,), torch.bfloat16)
    grid = stream_grid(torch.npu.current_stream())
    if ubmem_ctx is not None:
        if not ubmem_ctx.config.enable_large_ag_2d:
            raise ValueError("Fused full vocabulary logits require large 2D gather")
        program = _compile(rows, grid, publish=True, pause=ubmem_ctx.config.poll_pause_cycles)
        out = x.new_empty((rows, 129280))
        ubmem_ctx.prepare_launch(x, aic=grid.num_aic, aiv=grid.num_aiv)
        program(x, weight, ubmem_ctx.window, out.view(-1), ubmem_ctx.rank)
        return out, None
    out = x.new_empty((rows, 16160))
    if greedy:
        from .lmhead_greedy import compile_greedy

        pairs = x.new_empty((1, 96), dtype=torch.float32)
        compile_greedy(grid)(x, weight, out, pairs.view(-1))
        return out, pairs
    _compile(rows, grid)(x, weight, out)
    return out, None
