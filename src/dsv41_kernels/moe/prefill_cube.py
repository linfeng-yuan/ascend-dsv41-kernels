# SPDX-License-Identifier: Apache-2.0
"""Expert-major MXFP4 grouped matmuls over the existing TP8 NZ weight planes."""

from .._internal.programs import device_program
from .fp4_moe import DN_BIG, KP, N_UP, TARGET_EXPERTS, UP_STEP, UP_TILE, H

# Each input is represented by four independent E2M1 rows, never reduced by Cube.
ROUTES_PER_TILE = 16
SLICES = 4
M = ROUTES_PER_TILE * SLICES
CHUNK_TOKENS = 2052  # A padded 2K chunk fits in one pass with < 1 GiB of FP32 projections.


@device_program
def compile_grouped_fp4(cores: int, down: bool):
    """Reuse a whole expert NZ tile in L1 across all M tiles assigned to this core."""
    from .._internal import ascendc
    from .._internal.core_grid import CoreGrid

    aot = ascendc.program("prefill_cube_down" if down else "prefill_cube_up", CoreGrid(cores, 2 * cores))
    if aot is not None:
        return aot
    import cannbotdsl as d
    from cannbotdsl import (
        Buffer,
        MemLoc,
        copy_options,
        get_block_idx,
        host,
        is_aic,
        kernel,
        mem_copy,
        scalar,
    )
    from cannbotdsl import dtypes as dt
    from cannbotdsl.ops.cube import enable_fp8, set_fp32_mode, set_mmad_direction
    from cannbotdsl.ops.matmul import matmul
    from cannbotdsl.tensor import from_tensor, make_layout, tile_slice

    k, n, width, step = (KP, DN_BIG, H, KP) if down else (H, UP_TILE, N_UP, UP_STEP)
    cols = width // n
    steps = k // step
    tile_bytes = n * k // 2
    scale_stride = 32 if down else H // 32
    output_rows = d.Dim("output_rows", min=144, max=CHUNK_TOKENS * 24)
    ts = d.TensorSpec

    @kernel(schedmode=1)
    def grouped(x, sx, w, sw, ends, dst):
        if is_aic():
            set_mmad_direction("n")
            set_fp32_mode()
            enable_fp8()
            a_l1 = Buffer(MemLoc.L1, dt.fp4x2_e2m1, make_layout((M, k)))
            sa_l1 = Buffer(MemLoc.L1, dt.float8_e8m0, make_layout((k // 32, M))).permute(1, 0)
            b_l1 = Buffer(MemLoc.L1, dt.fp4x2_e2m1, make_layout((n, k)))
            sb_l1 = Buffer(MemLoc.L1, dt.float8_e8m0, make_layout((k // 32, n)))
            ax = Buffer(MemLoc.L0A, dt.fp4x2_e2m1, make_layout((M, step)))
            bx = Buffer(MemLoc.L0B, dt.fp4x2_e2m1, make_layout((n, step)))
            acc = Buffer(MemLoc.L0C, dt.float32, make_layout((M, n)))
            core = dt.int64(get_block_idx())
            for task in d.range(core, TARGET_EXPERTS * cols, cores):
                expert = task // cols
                col = task % cols
                start = dt.int64(scalar.load_bypass(ends.ptr(expert)))
                stop = dt.int64(scalar.load_bypass(ends.ptr(expert + 1)))
                if start < stop:
                    mem_copy(
                        from_tensor(b_l1, dt.uint8, make_layout((tile_bytes,)), data_format="nd"),
                        from_tensor(w, dt.uint8, make_layout((tile_bytes,)), offset=task * tile_bytes),
                    )
                    scale_src = (
                        from_tensor(
                            sw,
                            dt.float8_e8m0,
                            make_layout((k // 64, n, 2)),
                            offset=task * (k // 32) * n,
                            data_format="nd",
                        )
                        .permute(0, 2, 1)
                        .flatten(0, 1)
                    )
                    mem_copy(sb_l1, scale_src)
                    for first in d.range(start, stop, ROUTES_PER_TILE):
                        live = stop - first if stop - first < ROUTES_PER_TILE else dt.int64(ROUTES_PER_TILE)
                        r = first * SLICES
                        rows = live * SLICES
                        mem_copy(
                            a_l1[:rows, None],
                            from_tensor(x, dt.fp4x2_e2m1, make_layout((M, k)), offset=r * (k // 2))[:rows, None],
                        )
                        mem_copy(sa_l1[:rows, None], sx[r : r + rows, : k // 32].view(dtype=dt.float8_e8m0))
                        for j in d.range(steps):
                            mem_copy(
                                ax,
                                tile_slice(a_l1, (M, step), (0, j)),
                                options=copy_options(mx_scale=tile_slice(sa_l1, (M, step // 32), (0, j))),
                            )
                            mem_copy(
                                bx,
                                tile_slice(b_l1, (n, step), (0, j)),
                                options=copy_options(mx_scale=tile_slice(sb_l1, (step // 32, n), (j, 0))),
                            )
                            acc = matmul(acc, ax, bx, init=(j == 0), mx_mode=True)
                        mem_copy(dst[r : r + rows, col * n : (col + 1) * n], acc[:rows, None])

    @host
    def run(x: d.Tensor, sx: d.Tensor, w: d.Tensor, sw: d.Tensor, ends: d.Tensor, dst: d.Tensor):
        grouped[cores](x, sx, w, sw, ends, dst)

    return d.compile(
        run,
        ts((output_rows, k // 2), dt.uint8),
        ts((output_rows, scale_stride), dt.uint8),
        ts((TARGET_EXPERTS * width * k // 2,), dt.uint8),
        ts((TARGET_EXPERTS * width * (k // 32),), dt.uint8),
        ts((TARGET_EXPERTS + 1,), dt.int32),
        ts((output_rows, width), dt.float32 if down else dt.bfloat16),
    )
