# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused MXFP4 query quantization for the DeepSeek V4.1 A5 indexer."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# Eight packed K/scale pairs per A5 fold group.
FOLDED_GROUP_ROWS = 8
FOLDED_ROW_BYTES = FOLDED_GROUP_ROWS * (64 + 4)

_INDEXER_WIDTH = 128
_GROUP_SIZE = 32
_GROUP_COUNT = _INDEXER_WIDTH // _GROUP_SIZE
_PACKED_WIDTH = _INDEXER_WIDTH // 2


@triton.jit
def _select_group_value(group, value0, value1, value2, value3):
    return tl.where(
        group == 0,
        value0,
        tl.where(group == 1, value1, tl.where(group == 2, value2, value3)),
    )


@triton.jit
def _ceil_e8m0_scale_byte(scale):
    """Encode ceil(log2(scale)) as a finite E8M0 exponent byte."""
    bits = scale.to(tl.int32, bitcast=True)
    exponent = (bits >> 23) & 0xFF
    mantissa = bits & 0x7FFFFF
    exponent += mantissa != 0
    return tl.minimum(tl.maximum(exponent, 1), 254)


@triton.jit
def _fp4_e2m1_code(value):
    """Match the reference's lower-code tie break and signed-zero encoding."""
    magnitude = tl.minimum(tl.abs(value), 6.0)
    code = (magnitude > 0.25).to(tl.uint8)
    code += (magnitude > 0.75).to(tl.uint8)
    code += (magnitude > 1.25).to(tl.uint8)
    code += (magnitude > 1.75).to(tl.uint8)
    code += (magnitude > 2.5).to(tl.uint8)
    code += (magnitude > 3.5).to(tl.uint8)
    code += (magnitude > 5.0).to(tl.uint8)
    # Keep a negative-zero code for negative values quantized to zero, exactly
    # like ``_pack_fp4``. IEEE negative zero itself compares equal to zero.
    sign = (value < 0).to(tl.uint8)
    return code | (sign << 3)


@triton.jit
def _quantize_mxfp4_indexer_kernel(
    input_ptr,
    data_ptr,
    scale_ptr,
    BLOCK_WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_WIDTH)
    values = tl.load(input_ptr + row * BLOCK_WIDTH + offsets).to(tl.float32)
    magnitudes = tl.abs(values)

    amax0 = tl.max(tl.where(offsets < GROUP_SIZE, magnitudes, 0.0), axis=0)
    amax1 = tl.max(
        tl.where((offsets >= GROUP_SIZE) & (offsets < 2 * GROUP_SIZE), magnitudes, 0.0),
        axis=0,
    )
    amax2 = tl.max(
        tl.where((offsets >= 2 * GROUP_SIZE) & (offsets < 3 * GROUP_SIZE), magnitudes, 0.0),
        axis=0,
    )
    amax3 = tl.max(tl.where(offsets >= 3 * GROUP_SIZE, magnitudes, 0.0), axis=0)

    # The eager golden computes ceil(log2(max(amax, 6*2^-126) / 6)).
    # Dividing the minimum by six yields the smallest finite E8M0 scale.
    min_amax = 6.0 * 2.0**-126
    scale0 = tl.maximum(amax0, min_amax) / 6.0
    scale1 = tl.maximum(amax1, min_amax) / 6.0
    scale2 = tl.maximum(amax2, min_amax) / 6.0
    scale3 = tl.maximum(amax3, min_amax) / 6.0

    exponent0 = _ceil_e8m0_scale_byte(scale0)
    exponent1 = _ceil_e8m0_scale_byte(scale1)
    exponent2 = _ceil_e8m0_scale_byte(scale2)
    exponent3 = _ceil_e8m0_scale_byte(scale3)
    packed_scale = exponent0 | (exponent1 << 8) | (exponent2 << 16) | (exponent3 << 24)
    tl.store(scale_ptr + row, packed_scale)

    pair_offsets = tl.arange(0, BLOCK_WIDTH // 2)
    even_offsets = pair_offsets * 2
    odd_offsets = even_offsets + 1
    even_group = even_offsets // GROUP_SIZE
    odd_group = odd_offsets // GROUP_SIZE
    even_exponent = _select_group_value(even_group, exponent0, exponent1, exponent2, exponent3)
    odd_exponent = _select_group_value(odd_group, exponent0, exponent1, exponent2, exponent3)
    even_scale = (even_exponent << 23).to(tl.float32, bitcast=True)
    odd_scale = (odd_exponent << 23).to(tl.float32, bitcast=True)
    even = tl.load(input_ptr + row * BLOCK_WIDTH + even_offsets).to(tl.float32) / even_scale
    odd = tl.load(input_ptr + row * BLOCK_WIDTH + odd_offsets).to(tl.float32) / odd_scale
    even_code = _fp4_e2m1_code(even)
    odd_code = _fp4_e2m1_code(odd)
    packed = (even_code & 0x0F) | ((odd_code & 0x0F) << 4)
    tl.store(data_ptr + row * (BLOCK_WIDTH // 2) + pair_offsets, packed)


@triton.jit
def _cmp_e2m1(value):
    # KvCompressEpilogV2 uses round-to-nearest-even, including signed zero.
    mag = tl.abs(value)
    code = (mag > 0.25).to(tl.uint8)
    code += (mag >= 0.75).to(tl.uint8)
    code += (mag > 1.25).to(tl.uint8)
    code += (mag >= 1.75).to(tl.uint8)
    code += (mag > 2.5).to(tl.uint8)
    code += (mag >= 3.5).to(tl.uint8)
    code += (mag > 5.0).to(tl.uint8)
    return code | ((value.to(tl.int32, bitcast=True) >> 28).to(tl.uint8) & 8)


@triton.jit
def _index_bf16_boundary(x):
    # The MIX backend can cancel consecutive f32 -> bf16 -> f32 casts.
    # Keep the RNE operation observable even when it feeds FP32 arithmetic.
    bits = x.to(tl.uint32, bitcast=True)
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return rounded.to(tl.float32, bitcast=True)


@triton.jit
def _project_index_row(latent, weight, row, DIRECT: tl.constexpr):
    # One row per program. Pad only the Cube M dimension; the K reduction
    # is a single 512-channel BF16 dot with FP32 accumulation.
    m = tl.arange(0, 16)
    n = tl.arange(0, 128)
    k = tl.arange(0, 512)
    x = tl.load(latent + row * 512 + k[None, :] + m[:, None] * 0)
    w = tl.load(weight + n[:, None] * 512 + k[None, :])
    if DIRECT:
        # This program consumes only the first row. Gather its pairs directly
        # instead of masking out the 15 M-padding rows and summing zeros.
        return tl.reshape(tl.dot(x, tl.trans(w)), (2048,))
    else:
        dots = tl.dot(x, tl.trans(w))
        values = tl.sum(tl.where(m[:, None] == 0, dots, 0.0), axis=0)
        return _index_bf16_boundary(values)


@triton.jit
def _write_cmp_row(row, latent, cos, sin, flat, cache, PAGE_STRIDE, ROWS: tl.constexpr, ROTATE: tl.constexpr):
    pair = tl.arange(0, 256)
    chan = pair * 2
    x = tl.load(latent + row * 512 + chan).to(tl.float32)
    y = tl.load(latent + row * 512 + chan + 1).to(tl.float32)
    c = tl.load(cos + row * 64 + chan % 64)
    s = tl.load(sin + row * 64 + chan % 64)
    even = tl.where(chan >= 448, (x * c - y * s).to(tl.bfloat16).to(tl.float32), x)
    odd = tl.where(chan >= 448, (y * c + x * s).to(tl.bfloat16).to(tl.float32), y)
    if ROTATE:
        # The seven-row reference rotates the caller's latent in place.
        tl.store(latent + row * 512 + chan, even, mask=chan >= 448)
        tl.store(latent + row * 512 + chan + 1, odd, mask=chan >= 448)
    maxima = tl.max(tl.reshape(tl.maximum(tl.abs(even), tl.abs(odd)), (32, 8)), 1)
    biased = maxima.to(tl.int32, bitcast=True) >> 23
    exp = tl.maximum(biased - 2, 0)
    reciprocal = tl.where(biased == 0, 0, 254 - exp)
    inv = (reciprocal << 23).to(tl.float32, bitcast=True)
    factors = tl.reshape(tl.broadcast_to(inv[:, None], (32, 8)), (256,))
    data = _cmp_e2m1(even * factors) | (_cmp_e2m1(odd * factors) << 4)
    index = tl.load(flat + row).to(tl.int64)
    base = index // ROWS * PAGE_STRIDE + index % ROWS * 320
    tl.store(cache + base + pair, data, mask=index >= 0)
    # A group of 16 elements has one BF16 power-of-two scale in the row tail.
    off = tl.arange(0, 64)
    scale = tl.reshape(tl.broadcast_to(exp[:, None], (32, 2)), (64,))
    scale_bytes = tl.where(off % 2 == 0, scale << 7, scale >> 1)
    tl.store(cache + base + 256 + off, scale_bytes.to(tl.uint8), mask=index >= 0)


@triton.jit
def _format_dense_query(
    row, query_sf_ptr, head_weight_ptr, dense_sf_ptr, bf16_weight_ptr, Heads: tl.constexpr, token_heads
):
    i = row * Heads + tl.arange(0, Heads)
    packed_sf = tl.load(query_sf_ptr + i)
    tl.store(dense_sf_ptr + i, packed_sf.to(tl.int16))
    packed_scale_word_bits: tl.constexpr = 16
    tl.store(dense_sf_ptr + token_heads + i, (packed_sf >> packed_scale_word_bits).to(tl.int16))
    tl.store(bf16_weight_ptr + i, tl.load(head_weight_ptr + i).to(tl.bfloat16))


@triton.jit
def _write_mxfp4_indexer_cache_kernel(
    input_ptr,
    slots_ptr,
    data_cache_ptr,
    scale_cache_ptr,
    folded_ptr,
    query_sf_ptr,
    head_weight_ptr,
    dense_sf_ptr,
    bf16_weight_ptr,
    Heads: tl.constexpr,
    token_heads,
    DATA_PAGE_STRIDE,
    DATA_ROW_STRIDE,
    SCALE_PAGE_STRIDE,
    SCALE_ROW_STRIDE,
    folded_page_stride,
    folded_group_stride,
    FoldRows: tl.constexpr,
    BLOCK_WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    GROUP_COUNT: tl.constexpr,
    latent=None,
    cos_ptr=None,
    sin_ptr=None,
    flat=None,
    cmp_cache=None,
    cmp_pitch=None,
    CMP_ROWS: tl.constexpr = 0,
    DECODE_T: tl.constexpr = 6,
    projection=None,
    norm_weight=None,
    NORM_EPS: tl.constexpr = 0.0,
    DIRECT: tl.constexpr = False,
):
    row = tl.program_id(0)
    if CMP_ROWS:
        if row >= DECODE_T:
            if Heads and DIRECT:
                _format_dense_query(
                    row - DECODE_T, query_sf_ptr, head_weight_ptr, dense_sf_ptr, bf16_weight_ptr, Heads, token_heads
                )
            _write_cmp_row(
                row - DECODE_T, latent, cos_ptr, sin_ptr, flat, cmp_cache, cmp_pitch, CMP_ROWS, DECODE_T == 7
            )
            return
    # Index K may be padding while the corresponding decode query is live.
    # Format every query row, independently of the K write mask below.
    if Heads and not DIRECT:
        _format_dense_query(row, query_sf_ptr, head_weight_ptr, dense_sf_ptr, bf16_weight_ptr, Heads, token_heads)
    # Cache page strides can make the byte offset exceed INT32_MAX even when
    # the page index itself fits in int32 (for example, page 16384 with a
    # 128-KiB page starts at byte 2**31).  Widen before multiplying by the
    # strides so Triton performs the address calculation in 64 bits.
    page = tl.load(slots_ptr + row * 2).to(tl.int64)
    slot = tl.load(slots_ptr + row * 2 + 1).to(tl.int64)
    valid = (page >= 0) & (slot >= 0)
    if CMP_ROWS:
        pair_offsets = tl.arange(0, BLOCK_WIDTH // 2)
        even_offsets = pair_offsets * 2
        odd_offsets = even_offsets + 1
        if projection is not None:
            key = _project_index_row(latent, projection, row, DIRECT)
            even = tl.gather(key, even_offsets, axis=0)
            odd = tl.gather(key, odd_offsets, axis=0)
            if DIRECT:
                even = _index_bf16_boundary(even)
                odd = _index_bf16_boundary(odd)
        else:
            even = tl.load(input_ptr + row * BLOCK_WIDTH + even_offsets).to(tl.float32)
            odd = tl.load(input_ptr + row * BLOCK_WIDTH + odd_offsets).to(tl.float32)
        if norm_weight is not None:
            if DECODE_T == 7 and projection is not None:
                # Native 128-wide RMSNorm folds elements 64 apart first.
                left = tl.gather(key, pair_offsets, axis=0)
                right = tl.gather(key, pair_offsets + 64, axis=0)
                square_sum = tl.sum(left * left + right * right, 0)
                var = square_sum / BLOCK_WIDTH + NORM_EPS
                # Preserve the native reciprocal-square-root correction with
                # the error of the rounded square included in the residual.
                rs = 1.0 / tl.sqrt(var)
                sq = rs * rs
                error = tl.fma(rs, rs, -sq)
                residual = tl.fma(-var, sq, 1.0)
                residual = tl.fma(-var, error, residual)
                inv = tl.fma(rs * 0.5, residual, rs)
            else:
                square_sum = tl.sum(even * even + odd * odd, 0)
                inv = tl.rsqrt(square_sum / BLOCK_WIDTH + NORM_EPS)
            ge = tl.load(norm_weight + even_offsets).to(tl.float32)
            go = tl.load(norm_weight + odd_offsets).to(tl.float32)
            even = _index_bf16_boundary(even * inv * ge)
            odd = _index_bf16_boundary(odd * inv * go)
        # Preserve the BF16 boundary before finding each 32-channel maximum.
        col = even_offsets % 64
        c = tl.load(cos_ptr + row * 64 + col)
        s = tl.load(sin_ptr + row * 64 + col)
        x = _index_bf16_boundary(even * c - odd * s)
        y = _index_bf16_boundary(odd * c + even * s)
        even = tl.where(even_offsets >= 64, x, even)
        odd = tl.where(even_offsets >= 64, y, odd)
        peaks = tl.maximum(tl.abs(even), tl.abs(odd))
        maxima = tl.max(tl.reshape(peaks, (GROUP_COUNT, GROUP_SIZE // 2)), 1)
        exponents = _ceil_e8m0_scale_byte(tl.maximum(maxima, 6.0 * 2.0**-126) / 6.0)
        group_offsets = tl.arange(0, GROUP_COUNT)
        scale_base = page * SCALE_PAGE_STRIDE + slot * SCALE_ROW_STRIDE
        tl.store(scale_cache_ptr + scale_base + group_offsets, exponents, mask=valid)
        scales = (exponents << 23).to(tl.float32, bitcast=True)
        blocks = tl.broadcast_to(scales[:, None], (GROUP_COUNT, GROUP_SIZE // 2))
        scale = tl.reshape(blocks, (BLOCK_WIDTH // 2,))
        even = even / scale
        odd = odd / scale
    else:
        offsets = tl.arange(0, BLOCK_WIDTH)
        values = tl.load(input_ptr + row * BLOCK_WIDTH + offsets).to(tl.float32)
        magnitudes = tl.abs(values)

        amax0 = tl.max(tl.where(offsets < GROUP_SIZE, magnitudes, 0.0), axis=0)
        amax1 = tl.max(
            tl.where((offsets >= GROUP_SIZE) & (offsets < 2 * GROUP_SIZE), magnitudes, 0.0),
            axis=0,
        )
        amax2 = tl.max(
            tl.where((offsets >= 2 * GROUP_SIZE) & (offsets < 3 * GROUP_SIZE), magnitudes, 0.0),
            axis=0,
        )
        amax3 = tl.max(tl.where(offsets >= 3 * GROUP_SIZE, magnitudes, 0.0), axis=0)
        min_amax = 6.0 * 2.0**-126
        exponent0 = _ceil_e8m0_scale_byte(tl.maximum(amax0, min_amax) / 6.0)
        exponent1 = _ceil_e8m0_scale_byte(tl.maximum(amax1, min_amax) / 6.0)
        exponent2 = _ceil_e8m0_scale_byte(tl.maximum(amax2, min_amax) / 6.0)
        exponent3 = _ceil_e8m0_scale_byte(tl.maximum(amax3, min_amax) / 6.0)

        group_offsets = tl.arange(0, GROUP_COUNT)
        exponents = _select_group_value(
            group_offsets,
            exponent0,
            exponent1,
            exponent2,
            exponent3,
        )
        scale_base = page * SCALE_PAGE_STRIDE + slot * SCALE_ROW_STRIDE
        tl.store(scale_cache_ptr + scale_base + group_offsets, exponents, mask=valid)

        pair_offsets = tl.arange(0, BLOCK_WIDTH // 2)
        even_offsets = pair_offsets * 2
        odd_offsets = even_offsets + 1
        even_exponent = _select_group_value(
            even_offsets // GROUP_SIZE,
            exponent0,
            exponent1,
            exponent2,
            exponent3,
        )
        odd_exponent = _select_group_value(
            odd_offsets // GROUP_SIZE,
            exponent0,
            exponent1,
            exponent2,
            exponent3,
        )
        even_scale = (even_exponent << 23).to(tl.float32, bitcast=True)
        odd_scale = (odd_exponent << 23).to(tl.float32, bitcast=True)
        even = tl.load(input_ptr + row * BLOCK_WIDTH + even_offsets).to(tl.float32) / even_scale
        odd = tl.load(input_ptr + row * BLOCK_WIDTH + odd_offsets).to(tl.float32) / odd_scale
    packed = (_fp4_e2m1_code(even) & 0x0F) | ((_fp4_e2m1_code(odd) & 0x0F) << 4)
    data_base = page * DATA_PAGE_STRIDE + slot * DATA_ROW_STRIDE
    tl.store(data_cache_ptr + data_base + pair_offsets, packed, mask=valid)
    if FoldRows:
        group = slot // FoldRows
        lane = slot % FoldRows
        group_base = folded_ptr + page * folded_page_stride + group * folded_group_stride
        key_bytes = BLOCK_WIDTH // 2
        tl.store(group_base + lane * key_bytes + pair_offsets, packed, mask=valid)
        tl.store(group_base + FoldRows * key_bytes + lane * GROUP_COUNT + group_offsets, exponents, mask=valid)

    if CMP_ROWS and DECODE_T == 7:
        if projection is not None:
            _write_cmp_row(row, latent, cos_ptr, sin_ptr, flat, cmp_cache, cmp_pitch, CMP_ROWS, True)


def quantize_mxfp4_indexer(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize contiguous 128-wide rows to packed E2M1 and E8M0 scales.

    The result preserves the caller's leading dimensions: data has a final
    width of 64 bytes and scale has a final width of four bytes.
    """
    if x.shape[-1] != _INDEXER_WIDTH:
        raise ValueError(f"MXFP4 indexer width must be {_INDEXER_WIDTH}, got {x.shape[-1]}")
    contiguous = x.contiguous()
    rows = contiguous.numel() // _INDEXER_WIDTH
    data_i8 = torch.empty((rows, _PACKED_WIDTH), dtype=torch.int8, device=x.device)
    packed_scale = torch.empty((rows,), dtype=torch.int32, device=x.device)
    if rows:
        _quantize_mxfp4_indexer_kernel[(rows,)](
            contiguous,
            data_i8,
            packed_scale,
            BLOCK_WIDTH=_INDEXER_WIDTH,
            GROUP_SIZE=_GROUP_SIZE,
        )
    leading_shape = tuple(x.shape[:-1])
    data = data_i8.view(torch.uint8).reshape(*leading_shape, _PACKED_WIDTH)
    scale = packed_scale.view(torch.uint8).reshape(*leading_shape, _GROUP_COUNT)
    return data, scale


def write_mxfp4_indexer_cache(
    x: torch.Tensor,
    slots: torch.Tensor,
    data_cache: torch.Tensor,
    scale_cache: torch.Tensor,
    *,
    dense_query: tuple[torch.Tensor, torch.Tensor] | None = None,
    folded: torch.Tensor | None = None,
    decode_kv: tuple[torch.Tensor, ...] | None = None,
    decode_index_norm: tuple[torch.Tensor, float] | None = None,
    projection: torch.Tensor | None = None,
    fused_cache_publish: bool = True,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Quantize ``x[T,128]`` and write strided A5 cache planes in one launch."""
    if x.ndim != 2 or x.shape[1] != _INDEXER_WIDTH:
        raise ValueError(f"index K must be [T,{_INDEXER_WIDTH}], got {tuple(x.shape)}")
    if slots.shape != (x.shape[0], 2) or slots.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"slots must be INT32/64[T,2], got {slots.dtype}{tuple(slots.shape)}")
    expected_data_tail = (1, _PACKED_WIDTH)
    expected_scale_tail = (1, _GROUP_COUNT)
    if data_cache.ndim != 4 or tuple(data_cache.shape[2:]) != expected_data_tail:
        raise ValueError(f"data cache must end in {expected_data_tail}, got {tuple(data_cache.shape)}")
    if scale_cache.ndim != 4 or tuple(scale_cache.shape[2:]) != expected_scale_tail:
        raise ValueError(f"scale cache must end in {expected_scale_tail}, got {tuple(scale_cache.shape)}")
    if data_cache.dtype != torch.uint8 or scale_cache.dtype != torch.uint8:
        raise ValueError("A5 index cache data and scale planes must be uint8")
    if folded is not None:
        pages, rows = data_cache.shape[:2]
        if rows % FOLDED_GROUP_ROWS:
            raise ValueError("A5 index page size must be divisible by eight")
        expected_folded = (pages, rows // FOLDED_GROUP_ROWS, 1, FOLDED_ROW_BYTES)
        if (
            folded.shape != expected_folded
            or folded.stride(-1) != 1
            or folded.dtype != torch.uint8
            or folded.device != data_cache.device
        ):
            raise ValueError("A5 folded index cache requires a byte plane with eight K/scale pairs per group")
    heads = 0
    query_sf = weights = dense_sf = bf16_weights = None
    if dense_query is not None:
        sf, w = dense_query
        if (
            w.shape == (x.shape[0], 32)
            and w.dtype == torch.float32
            and w.is_contiguous()
            and sf.shape in ((*w.shape, 2, 2), (*w.shape, 4))
            and sf.dtype == torch.uint8
            and sf.is_contiguous()
            and sf.storage_offset() % 4 == 0
        ):
            heads = w.shape[1]
            query_sf = sf.view(-1, 4).view(torch.int32)
            weights = w
            dense_sf = torch.empty_strided((w.numel(), 2), (1, w.numel()), dtype=torch.int16, device=w.device)
            bf16_weights = torch.empty_like(w, dtype=torch.bfloat16)
    if decode_kv is not None and x.shape[0] not in (6, 7):
        raise ValueError("joint cache writes require six or seven decode rows")
    if projection is not None and (
        decode_kv is None
        or decode_index_norm is None
        or x.shape[0] not in (6, 7)
        or projection.shape != (128, 512)
        or projection.dtype != torch.bfloat16
        or projection.device != x.device
        or not projection.is_contiguous()
    ):
        raise ValueError("unexpected index K projection layout")
    norm_weight, norm_eps = decode_index_norm if decode_index_norm is not None else (None, 0.0)
    if norm_weight is not None and (
        decode_kv is None
        or norm_weight.shape != (_INDEXER_WIDTH,)
        or norm_weight.dtype != x.dtype
        or x.dtype != torch.bfloat16
        or norm_weight.device != x.device
        or not norm_weight.is_contiguous()
    ):
        raise ValueError("joint index normalization requires a contiguous index norm weight")
    if x.shape[0]:
        latent, cos, sin, flat, cache = decode_kv if decode_kv is not None else (None,) * 5
        direct = projection is not None and x.shape[0] == 6 and fused_cache_publish
        _write_mxfp4_indexer_cache_kernel[
            (2 * x.shape[0] if cache is not None and (len(x) == 6 or projection is None) else x.shape[0],)
        ](
            None if projection is not None else x.contiguous(),
            slots.contiguous(),
            data_cache,
            scale_cache,
            folded,
            query_sf,
            weights,
            dense_sf,
            bf16_weights,
            heads,
            heads * x.shape[0] if heads else 0,
            data_cache.stride(0),
            data_cache.stride(1),
            scale_cache.stride(0),
            scale_cache.stride(1),
            folded.stride(0) if folded is not None else 0,
            folded.stride(1) if folded is not None else 0,
            FoldRows=FOLDED_GROUP_ROWS if folded is not None else 0,
            BLOCK_WIDTH=_INDEXER_WIDTH,
            GROUP_SIZE=_GROUP_SIZE,
            GROUP_COUNT=_GROUP_COUNT,
            latent=latent,
            cos_ptr=cos,
            sin_ptr=sin,
            flat=flat,
            cmp_cache=cache,
            cmp_pitch=cache.stride(0) if cache is not None else None,
            CMP_ROWS=cache.shape[1] if cache is not None else 0,
            DECODE_T=x.shape[0] if cache is not None else 6,
            projection=projection,
            norm_weight=norm_weight,
            NORM_EPS=norm_eps,
            DIRECT=direct,
            **({"multibuffer": False} if direct else {}),
        )
    return None if dense_sf is None else (dense_sf, bf16_weights)
