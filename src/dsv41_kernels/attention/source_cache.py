"""Six-row TP8 indexed source projection, compression and A5 cache publication."""

from functools import cache

import torch

from .._internal.core_grid import TRACK_F_GRID, stream_grid
from .._internal.sync_contract import (
    STANDALONE_SOURCE_INDEX_READY,
    STANDALONE_SOURCE_LATENT_CUBE_READY,
    STANDALONE_SOURCE_LATENT_VEC_READY,
)


def _index_projection():
    import cannbotdsl as d
    from cannbotdsl import PIPE, Buffer, MemLoc, Tensor, copy_options, get_block_idx, mem_copy
    from cannbotdsl import dtypes as dt
    from cannbotdsl.ops.cube import set_mmad_direction
    from cannbotdsl.ops.matmul import matmul
    from cannbotdsl.tensor import make_layout, tile_slice

    @d.jit
    def project(x: Tensor, w: Tensor, out: Tensor, latent_ready):
        set_mmad_direction("n")
        tile = get_block_idx()
        a1 = Buffer(MemLoc.L1, dt.bfloat16, make_layout((16, 512)))
        b1 = Buffer(MemLoc.L1, dt.bfloat16, make_layout((64, 512)))
        a0 = Buffer(MemLoc.L0A, dt.bfloat16, make_layout((16, 512)))
        b0 = Buffer(MemLoc.L0B, dt.bfloat16, make_layout((64, 512)))
        c = Buffer(MemLoc.L0C, dt.float32, make_layout((16, 64)))
        mem_copy(b1, tile_slice(w, (64, 512), (tile, 0)))
        latent_ready.wait(PIPE.S)
        mem_copy(a1[:6, None], x)
        mem_copy(a0, a1)
        mem_copy(b0, b1)
        matmul(c, a0, b0, init=True, unit_flag=3)
        mem_copy(tile_slice(out, (6, 64), (0, tile)), c[:6, None], options=copy_options(unit_flag=3))

    return project


def _index_norm():
    import cannbotdsl as d
    from cannbotdsl import PIPE, Buffer, MemLoc, Tensor, get_block_idx, jit, mem_copy
    from cannbotdsl import dtypes as dt
    from cannbotdsl.lang.vf import vf
    from cannbotdsl.ops import reg
    from cannbotdsl.ops.reg.cast import RoundingMode
    from cannbotdsl.ops.sync import vec_pipe_barrier
    from cannbotdsl.tensor import make_layout

    @jit
    def bf16_boundary(value, mask):
        bits = reg.vreinterpret(value, dt.uint32)
        one = reg.vdups(dt.uint32(1), dtype=dt.uint32)
        tie = reg.vbitwise_and(reg.vshr(bits, 16, mask=mask), one, mask=mask)
        increment = reg.vadds(tie, dt.uint32(0x7FFF), mask=mask)
        rounded = reg.vadd(bits, increment, mask=mask)
        top = reg.vdups(dt.uint32(0xFFFF0000), dtype=dt.uint32)
        return reg.vreinterpret(reg.vbitwise_and(rounded, top, mask=mask), dt.float32)

    @d.jit
    def norm(x: Tensor, gamma: Tensor, cos: Tensor, sin: Tensor, out: Tensor, eps: dt.float32):
        row = dt.int64(get_block_idx())
        x_ub = Buffer(MemLoc.UB, dt.bfloat16, make_layout((128,)))
        g_ub = Buffer(MemLoc.UB, dt.bfloat16, make_layout((128,)))
        x_float = Buffer(MemLoc.UB, dt.float32, make_layout((128,)))
        g_float = Buffer(MemLoc.UB, dt.float32, make_layout((128,)))
        c = Buffer(MemLoc.UB, dt.float32, make_layout((128,)))
        s = Buffer(MemLoc.UB, dt.float32, make_layout((128,)))
        result = Buffer(MemLoc.UB, dt.bfloat16, make_layout((128,)))
        mem_copy(x_ub, x[row : row + 1, None].reshape(128))
        mem_copy(g_ub, gamma)
        mem_copy(c[:64], cos[row : row + 1, None].reshape(64))
        mem_copy(s[:64], sin[row : row + 1, None].reshape(64))
        # Each cosine row is repeated for both the unrotated and rotated groups.
        mem_copy(c[64:], cos[row : row + 1, None].reshape(64))
        mem_copy(s[64:], sin[row : row + 1, None].reshape(64))
        vec_pipe_barrier(PIPE.ALL)
        with vf(mode="simd"):
            fm = reg.full_mask()
            for i in d.range_constexpr(2):
                xv = reg.vload_unpack(x_ub, i * 64, unpack_mode=reg.UnpackMode.B16_TO_B32)
                gv = reg.vload_unpack(g_ub, i * 64, unpack_mode=reg.UnpackMode.B16_TO_B32)
                reg.vstore(x_float, i * 64, reg.vcast(xv, dt.float32, mask=fm), fm)
                reg.vstore(g_float, i * 64, reg.vcast(gv, dt.float32, mask=fm), fm)
            reg.vmem_bar("vst_vld")
            even, odd = reg.vload_deinterleave(x_float, 0)
            ge, go = reg.vload_deinterleave(g_float, 0)
            sq = reg.vadd(reg.vmul(even, even, mask=fm), reg.vmul(odd, odd, mask=fm), mask=fm)
            total = reg.vdup(reg.vreduce_sum(sq, mask=fm), mask=fm)
            variance = reg.vadds(reg.vmuls(total, dt.float32(1 / 128), mask=fm), eps, mask=fm)
            one = reg.vdups(dt.float32(1), dtype=dt.float32)
            inv = reg.vdiv(one, reg.vsqrt(variance, mask=fm), mask=fm)
            xe = reg.vmul(reg.vmul(even, inv, mask=fm), ge, mask=fm)
            xo = reg.vmul(reg.vmul(odd, inv, mask=fm), go, mask=fm)
            xe = bf16_boundary(xe, fm)
            xo = bf16_boundary(xo, fm)
            ce, _ = reg.vload_deinterleave(c, 0)
            se, _ = reg.vload_deinterleave(s, 0)
            re = reg.vsub(reg.vmul(xe, ce, mask=fm), reg.vmul(xo, se, mask=fm), mask=fm)
            im = reg.vadd(reg.vmul(xo, ce, mask=fm), reg.vmul(xe, se, mask=fm), mask=fm)
            first, _ = reg.vinterleave(xe, xo)
            _, second = reg.vinterleave(re, im)
            reg.vstore_pack(
                result,
                0,
                reg.vcast(first, dt.bfloat16, mask=fm, rounding=RoundingMode.RN),
                fm,
                pack_mode=reg.PackMode.B32_TO_B16,
            )
            reg.vstore_pack(
                result,
                64,
                reg.vcast(second, dt.bfloat16, mask=fm, rounding=RoundingMode.RN),
                fm,
                pack_mode=reg.PackMode.B32_TO_B16,
            )
        vec_pipe_barrier(PIPE.ALL)
        mem_copy(out[row : row + 1, None].reshape(128), result)

    return norm


def _index_pack():
    import cannbotdsl as d
    from cannbotdsl import PIPE, Buffer, MemLoc, Tensor, get_block_idx, jit, mem_copy, scalar
    from cannbotdsl import dtypes as dt
    from cannbotdsl.lang.vf import vf
    from cannbotdsl.ops import reg
    from cannbotdsl.ops.sync import vec_pipe_barrier
    from cannbotdsl.tensor import from_tensor, make_layout

    @jit
    def index_codes(value, mask):
        raw = reg.vreinterpret(value, dt.uint16)
        magnitude = reg.vbitwise_and(raw, reg.vdups(dt.uint16(0x7FFF), dtype=dt.uint16), mask=mask)
        zero = reg.vdups(dt.uint16(0), dtype=dt.uint16)
        code = zero
        one = reg.vdups(dt.uint16(1), dtype=dt.uint16)
        cutoffs = (0x3E80, 0x3F40, 0x3FA0, 0x3FE0, 0x4020, 0x4060, 0x40A0)
        for i in d.range_constexpr(7):
            code = reg.vselect(
                reg.vadd(code, one, mask=mask), code, cond_mask=reg.vgts(magnitude, dt.uint16(cutoffs[i]), mask=mask)
            )
        sign = reg.vshl(reg.vshr(raw, 15, mask=mask), 3, mask=mask)
        sign = reg.vselect(sign, zero, cond_mask=reg.vgt(magnitude, zero, mask=mask))
        return reg.vbitwise_or(code, sign, mask=mask)

    @d.jit
    def pack(x: Tensor, out: Tensor, scale: Tensor):
        row = dt.int64(get_block_idx())
        x_ub = Buffer(MemLoc.UB, dt.bfloat16, make_layout((128,)))
        reciprocal = Buffer(MemLoc.UB, dt.uint16, make_layout((16,)))
        packed = Buffer(MemLoc.UB, dt.uint8, make_layout((64,)))
        exponents = Buffer(MemLoc.UB, dt.uint8, make_layout((32,)))
        mem_copy(x_ub, x[row : row + 1, None].reshape(128))
        vec_pipe_barrier(PIPE.ALL)
        with vf(mode="simd"):
            m16 = reg.full_mask(elem_bits=16)
            low4 = reg.update_mask(4, elem_bits=16)[0]
            low64 = reg.update_mask(64, elem_bits=16)[0]
            even, odd = reg.vload_deinterleave(x_ub, 0)
            absbits = reg.vdups(dt.uint16(0x7FFF), dtype=dt.uint16)
            mag_even = reg.vbitwise_and(reg.vreinterpret(even, dt.uint16), absbits, mask=m16)
            mag_odd = reg.vbitwise_and(reg.vreinterpret(odd, dt.uint16), absbits, mask=m16)
            group_max = reg.vreduce_max_datablock(reg.vmax(mag_even, mag_odd, mask=m16), mask=m16)
            exp = reg.vshr(group_max, 7, mask=m16)
            fraction = reg.vbitwise_and(group_max, reg.vdups(dt.uint16(127), dtype=dt.uint16), mask=m16)
            exp = reg.vselect(
                reg.vadds(exp, dt.uint16(1), mask=m16), exp, cond_mask=reg.vgts(fraction, dt.uint16(64), mask=m16)
            )
            exp = reg.vsub(reg.vmaxs(exp, dt.uint16(3), mask=m16), reg.vdups(dt.uint16(2), dtype=dt.uint16), mask=m16)
            inv = reg.vshl(reg.vsub(reg.vdups(dt.uint16(254), dtype=dt.uint16), exp, mask=m16), 7, mask=m16)
            reg.vstore(reciprocal, 0, inv, low4)
            reg.vstore_pack(exponents, 0, exp, low4, pack_mode=reg.PackMode.B16_TO_B8)
            reg.vmem_bar("vst_vld")
            mult = reg.vreinterpret(reg.vload_broadcast(reciprocal, 0, mode="datablock"), dt.bfloat16)
            even_code = index_codes(reg.vmul(even, mult, mask=m16), m16)
            odd_code = index_codes(reg.vmul(odd, mult, mask=m16), m16)
            value = reg.vbitwise_or(even_code, reg.vshl(odd_code, 4, mask=m16), mask=m16)
            reg.vstore_pack(packed, 0, value, low64, pack_mode=reg.PackMode.B16_TO_B8)
        vec_pipe_barrier(PIPE.ALL)
        mem_copy(out[row : row + 1, None].reshape(64), packed)
        bits = from_tensor(exponents, dt.uint32, make_layout((8,)))
        scalar.vec_store_bypass(scale.ptr(row), bits[0])

    return pack


def _index_norm_pack_write(folded):
    import cannbotdsl as d
    from cannbotdsl import PIPE, Buffer, MemLoc, Tensor, get_block_idx, jit, mem_copy, scalar
    from cannbotdsl import dtypes as dt
    from cannbotdsl.lang.vf import vf
    from cannbotdsl.ops import reg
    from cannbotdsl.ops.reg.cast import RoundingMode
    from cannbotdsl.ops.sync import vec_pipe_barrier
    from cannbotdsl.tensor import from_tensor, make_layout

    @jit
    def bf16_boundary(value, mask):
        bits = reg.vreinterpret(value, dt.uint32)
        one = reg.vdups(dt.uint32(1), dtype=dt.uint32)
        tie = reg.vbitwise_and(reg.vshr(bits, 16, mask=mask), one, mask=mask)
        increment = reg.vadds(tie, dt.uint32(0x7FFF), mask=mask)
        rounded = reg.vadd(bits, increment, mask=mask)
        top = reg.vdups(dt.uint32(0xFFFF0000), dtype=dt.uint32)
        return reg.vreinterpret(reg.vbitwise_and(rounded, top, mask=mask), dt.float32)

    @jit
    def index_codes(value, mask):
        raw = reg.vreinterpret(value, dt.uint16)
        magnitude = reg.vbitwise_and(raw, reg.vdups(dt.uint16(0x7FFF), dtype=dt.uint16), mask=mask)
        zero = reg.vdups(dt.uint16(0), dtype=dt.uint16)
        code = zero
        one = reg.vdups(dt.uint16(1), dtype=dt.uint16)
        cutoffs = (0x3E80, 0x3F40, 0x3FA0, 0x3FE0, 0x4020, 0x4060, 0x40A0)
        for i in d.range_constexpr(7):
            code = reg.vselect(
                reg.vadd(code, one, mask=mask), code, cond_mask=reg.vgts(magnitude, dt.uint16(cutoffs[i]), mask=mask)
            )
        sign = reg.vshl(reg.vshr(raw, 15, mask=mask), 3, mask=mask)
        sign = reg.vselect(sign, zero, cond_mask=reg.vgt(magnitude, zero, mask=mask))
        return reg.vbitwise_or(code, sign, mask=mask)

    @d.jit
    def norm_pack_write(
        x: Tensor,
        gamma: Tensor,
        cos: Tensor,
        sin: Tensor,
        slots: Tensor,
        data: Tensor,
        scales: Tensor,
        fold: Tensor,
        key_pitch: dt.int64,
        scale_pitch: dt.int64,
        fold_pitch: dt.int64,
        eps: dt.float32,
    ):
        row = dt.int64(get_block_idx())
        x_ub = Buffer(MemLoc.UB, dt.bfloat16, make_layout((128,)))
        g_ub = Buffer(MemLoc.UB, dt.bfloat16, make_layout((128,)))
        x_float = Buffer(MemLoc.UB, dt.float32, make_layout((128,)))
        g_float = Buffer(MemLoc.UB, dt.float32, make_layout((128,)))
        c = Buffer(MemLoc.UB, dt.float32, make_layout((128,)))
        s = Buffer(MemLoc.UB, dt.float32, make_layout((128,)))
        result = Buffer(MemLoc.UB, dt.bfloat16, make_layout((128,)))
        mem_copy(x_ub, x[row : row + 1, None].reshape(128))
        mem_copy(g_ub, gamma)
        mem_copy(c[:64], cos[row : row + 1, None].reshape(64))
        mem_copy(s[:64], sin[row : row + 1, None].reshape(64))
        # Each cosine row is repeated for both the unrotated and rotated groups.
        mem_copy(c[64:], cos[row : row + 1, None].reshape(64))
        mem_copy(s[64:], sin[row : row + 1, None].reshape(64))
        vec_pipe_barrier(PIPE.ALL)
        with vf(mode="simd"):
            fm = reg.full_mask()
            for i in d.range_constexpr(2):
                xv = reg.vload_unpack(x_ub, i * 64, unpack_mode=reg.UnpackMode.B16_TO_B32)
                gv = reg.vload_unpack(g_ub, i * 64, unpack_mode=reg.UnpackMode.B16_TO_B32)
                reg.vstore(x_float, i * 64, reg.vcast(xv, dt.float32, mask=fm), fm)
                reg.vstore(g_float, i * 64, reg.vcast(gv, dt.float32, mask=fm), fm)
            reg.vmem_bar("vst_vld")
            even, odd = reg.vload_deinterleave(x_float, 0)
            ge, go = reg.vload_deinterleave(g_float, 0)
            sq = reg.vadd(reg.vmul(even, even, mask=fm), reg.vmul(odd, odd, mask=fm), mask=fm)
            total = reg.vdup(reg.vreduce_sum(sq, mask=fm), mask=fm)
            variance = reg.vadds(reg.vmuls(total, dt.float32(1 / 128), mask=fm), eps, mask=fm)
            one = reg.vdups(dt.float32(1), dtype=dt.float32)
            inv = reg.vdiv(one, reg.vsqrt(variance, mask=fm), mask=fm)
            xe = reg.vmul(reg.vmul(even, inv, mask=fm), ge, mask=fm)
            xo = reg.vmul(reg.vmul(odd, inv, mask=fm), go, mask=fm)
            xe = bf16_boundary(xe, fm)
            xo = bf16_boundary(xo, fm)
            ce, _ = reg.vload_deinterleave(c, 0)
            se, _ = reg.vload_deinterleave(s, 0)
            re = reg.vsub(reg.vmul(xe, ce, mask=fm), reg.vmul(xo, se, mask=fm), mask=fm)
            im = reg.vadd(reg.vmul(xo, ce, mask=fm), reg.vmul(xe, se, mask=fm), mask=fm)
            first, _ = reg.vinterleave(xe, xo)
            _, second = reg.vinterleave(re, im)
            reg.vstore_pack(
                result,
                0,
                reg.vcast(first, dt.bfloat16, mask=fm, rounding=RoundingMode.RN),
                fm,
                pack_mode=reg.PackMode.B32_TO_B16,
            )
            reg.vstore_pack(
                result,
                64,
                reg.vcast(second, dt.bfloat16, mask=fm, rounding=RoundingMode.RN),
                fm,
                pack_mode=reg.PackMode.B32_TO_B16,
            )
        reciprocal = Buffer(MemLoc.UB, dt.uint16, make_layout((16,)))
        packed = Buffer(MemLoc.UB, dt.uint8, make_layout((64,)))
        exponents = Buffer(MemLoc.UB, dt.uint8, make_layout((32,)))
        vec_pipe_barrier(PIPE.ALL)
        with vf(mode="simd"):
            m16 = reg.full_mask(elem_bits=16)
            low4 = reg.update_mask(4, elem_bits=16)[0]
            low64 = reg.update_mask(64, elem_bits=16)[0]
            even, odd = reg.vload_deinterleave(result, 0)
            absbits = reg.vdups(dt.uint16(0x7FFF), dtype=dt.uint16)
            mag_even = reg.vbitwise_and(reg.vreinterpret(even, dt.uint16), absbits, mask=m16)
            mag_odd = reg.vbitwise_and(reg.vreinterpret(odd, dt.uint16), absbits, mask=m16)
            group_max = reg.vreduce_max_datablock(reg.vmax(mag_even, mag_odd, mask=m16), mask=m16)
            exp = reg.vshr(group_max, 7, mask=m16)
            fraction = reg.vbitwise_and(group_max, reg.vdups(dt.uint16(127), dtype=dt.uint16), mask=m16)
            exp = reg.vselect(
                reg.vadds(exp, dt.uint16(1), mask=m16), exp, cond_mask=reg.vgts(fraction, dt.uint16(64), mask=m16)
            )
            exp = reg.vsub(reg.vmaxs(exp, dt.uint16(3), mask=m16), reg.vdups(dt.uint16(2), dtype=dt.uint16), mask=m16)
            inv = reg.vshl(reg.vsub(reg.vdups(dt.uint16(254), dtype=dt.uint16), exp, mask=m16), 7, mask=m16)
            reg.vstore(reciprocal, 0, inv, low4)
            reg.vstore_pack(exponents, 0, exp, low4, pack_mode=reg.PackMode.B16_TO_B8)
            reg.vmem_bar("vst_vld")
            mult = reg.vreinterpret(reg.vload_broadcast(reciprocal, 0, mode="datablock"), dt.bfloat16)
            even_code = index_codes(reg.vmul(even, mult, mask=m16), m16)
            odd_code = index_codes(reg.vmul(odd, mult, mask=m16), m16)
            value = reg.vbitwise_or(even_code, reg.vshl(odd_code, 4, mask=m16), mask=m16)
            reg.vstore_pack(packed, 0, value, low64, pack_mode=reg.PackMode.B16_TO_B8)
        vec_pipe_barrier(PIPE.ALL)
        page = dt.int64(slots[row, 0])
        slot = dt.int64(slots[row, 1])
        if page >= 0 and slot >= 0:
            vec_pipe_barrier(PIPE.ALL)
            mem_copy(from_tensor(data, dt.uint8, make_layout((64,)), offset=page * key_pitch + slot * 64), packed)
            sf = from_tensor(scales, dt.uint32, make_layout((1,)), offset=page * scale_pitch + slot * 4)
            word = from_tensor(exponents, dt.uint32, make_layout((8,)))[0]
            scalar.vec_store_bypass(sf.ptr(0), word)
            if d.const_expr(folded):
                group = page * fold_pitch + slot // 8 * 544
                lane = slot % 8
                mem_copy(from_tensor(fold, dt.uint8, make_layout((64,)), offset=group + lane * 64), packed)
                repeated = from_tensor(fold, dt.uint32, make_layout((1,)), offset=group + 512 + lane * 4)
                scalar.vec_store_bypass(repeated.ptr(0), word)

    return norm_pack_write


def _compressed_write(rows):
    import cannbotdsl as d
    from cannbotdsl import PIPE, Buffer, MemLoc, Tensor, get_block_idx, mem_copy
    from cannbotdsl import dtypes as dt
    from cannbotdsl.lang.vf import vf
    from cannbotdsl.ops import reg
    from cannbotdsl.ops.reg.cast import RoundingMode
    from cannbotdsl.ops.sync import vec_pipe_barrier
    from cannbotdsl.tensor import from_tensor, make_layout

    @d.jit
    def encode(x: Tensor, cos: Tensor, sin: Tensor, slots: Tensor, cache: Tensor, pitch: dt.int64):
        row = dt.int64(get_block_idx())
        slot = dt.int64(slots[row])
        if slot >= 0:
            latent = Buffer(MemLoc.UB, dt.bfloat16, make_layout((512,)))
            tail = Buffer(MemLoc.UB, dt.float32, make_layout((128,)))
            c = Buffer(MemLoc.UB, dt.float32, make_layout((128,)))
            s = Buffer(MemLoc.UB, dt.float32, make_layout((128,)))
            recip = Buffer(MemLoc.UB, dt.uint16, make_layout((64,)))
            scale_stage = Buffer(MemLoc.UB, dt.uint16, make_layout((128,)))
            packed = Buffer(MemLoc.UB, dt.uint8, make_layout((320,)))
            scale = from_tensor(packed, dt.uint16, make_layout((32,)), offset=256)
            quant = Buffer(MemLoc.UB, dt.fp4x2_e2m1, make_layout((512,)))
            qu32 = from_tensor(quant, dt.uint32, make_layout((64,)))
            mem_copy(latent, x[row : row + 1, None].reshape(512))
            mem_copy(c[:64], cos[row : row + 1, None].reshape(64))
            mem_copy(s[:64], sin[row : row + 1, None].reshape(64))
            vec_pipe_barrier(PIPE.ALL)
            with vf(mode="simd"):
                m32 = reg.full_mask()
                m16 = reg.full_mask(elem_bits=16)
                m8 = reg.full_mask(elem_bits=8)
                low8 = reg.update_mask(8, elem_bits=16)[0]
                low32 = reg.update_mask(32, elem_bits=16)[0]
                half32 = reg.update_mask(32)[0]
                xend = reg.vload_unpack(latent, 448, unpack_mode=reg.UnpackMode.B16_TO_B32)
                reg.vstore(tail, 0, reg.vcast(xend, dt.float32, mask=m32), m32)
                reg.vmem_bar("vst_vld")
                even, odd = reg.vload_deinterleave(tail, 0)
                ce, _ = reg.vload_deinterleave(c, 0)
                se, _ = reg.vload_deinterleave(s, 0)
                re = reg.vsub(reg.vmul(even, ce, mask=half32), reg.vmul(odd, se, mask=half32), mask=half32)
                im = reg.vadd(reg.vmul(odd, ce, mask=half32), reg.vmul(even, se, mask=half32), mask=half32)
                rotated, _ = reg.vinterleave(re, im)
                reg.vstore_pack(
                    latent,
                    448,
                    reg.vcast(rotated, dt.bfloat16, mask=m32, rounding=RoundingMode.RN),
                    m32,
                    pack_mode=reg.PackMode.B32_TO_B16,
                )
                reg.vmem_bar("vst_vld")
                absbits = reg.vdups(dt.uint16(0x7FFF), dtype=dt.uint16)
                zero = reg.vdups(dt.uint16(0), dtype=dt.uint16)
                two = reg.vdups(dt.uint16(2), dtype=dt.uint16)
                max_exp = reg.vdups(dt.uint16(254), dtype=dt.uint16)
                for chunk in d.range_constexpr(4):
                    xbits = reg.vreinterpret(reg.vload(latent, chunk * 128), dt.uint16)
                    peaks = reg.vreduce_max_datablock(reg.vbitwise_and(xbits, absbits, mask=m16), mask=m16)
                    biased = reg.vshr(peaks, 7, mask=m16)
                    exponent = reg.vsub(reg.vmax(biased, two, mask=m16), two, mask=m16)
                    power = reg.vshl(exponent, 7, mask=m16)
                    inverse = reg.vshl(reg.vsub(max_exp, exponent, mask=m16), 7, mask=m16)
                    inverse = reg.vselect(inverse, zero, cond_mask=reg.vgt(biased, zero, mask=m16))
                    reg.vstore(recip, chunk * 16, inverse, low8)
                    reg.vstore(scale_stage, chunk * 16, power, low8)
                reg.vmem_bar("vst_vld")
                columns = reg.varange(dt.uint16(0), dt.uint16)
                low = reg.vbitwise_and(columns, reg.vdups(dt.uint16(7), dtype=dt.uint16), mask=m16)
                high = reg.vbitwise_and(
                    reg.vshl(columns, 1, mask=m16), reg.vdups(dt.uint16(48), dtype=dt.uint16), mask=m16
                )
                offsets = reg.vbitwise_or(low, high, mask=m16)
                reg.vstore(scale, 0, reg.vgather_reg(reg.vload(scale_stage, 0), offsets), low32)
                for chunk in d.range_constexpr(4):
                    mul = reg.vreinterpret(reg.vload_broadcast(recip, chunk * 16, mode="datablock"), dt.bfloat16)
                    norm = reg.vmul(reg.vload(latent, chunk * 128), mul, mask=m16)
                    code = reg.vcast(
                        norm, dt.fp4x2_e2m1, mask=m16, rounding=RoundingMode.RN, reg_layout=reg.RegLayout.ZERO
                    )
                    reg.vstore(quant, 0, code, m8)
                    reg.vmem_bar("vst_vld")
                    reg.vstore_pack(packed, chunk * 64, reg.vload(qu32, 0), m32, pack_mode=reg.PackMode.B32_TO_B8)
            vec_pipe_barrier(PIPE.ALL)
            target = from_tensor(
                cache,
                dt.uint8,
                make_layout((320,)),
                offset=(slot // rows) * pitch + (slot % rows) * 320,
                data_format="nd",
            )
            mem_copy(target, packed)

    return encode


def _index_write(folded):
    import cannbotdsl as d
    from cannbotdsl import PIPE, Buffer, MemLoc, Tensor, get_block_idx, mem_copy, scalar
    from cannbotdsl import dtypes as dt
    from cannbotdsl.ops.sync import vec_pipe_barrier
    from cannbotdsl.tensor import from_tensor, make_layout

    @d.jit
    def scatter(
        key: Tensor,
        scale: Tensor,
        slots: Tensor,
        data: Tensor,
        scales: Tensor,
        fold: Tensor,
        key_pitch: dt.int64,
        scale_pitch: dt.int64,
        fold_pitch: dt.int64,
    ):
        row = dt.int64(get_block_idx())
        page = dt.int64(slots[row, 0])
        slot = dt.int64(slots[row, 1])
        if page >= 0 and slot >= 0:
            buf = Buffer(MemLoc.UB, dt.uint8, make_layout((64,)))
            mem_copy(buf, key[row : row + 1, None].reshape(64))
            vec_pipe_barrier(PIPE.ALL)
            mem_copy(from_tensor(data, dt.uint8, make_layout((64,)), offset=page * key_pitch + slot * 64), buf)
            sf = from_tensor(scales, dt.uint32, make_layout((1,)), offset=page * scale_pitch + slot * 4)
            word = dt.uint32(scale[row])
            scalar.vec_store_bypass(sf.ptr(0), word)
            if d.const_expr(folded):
                group = page * fold_pitch + slot // 8 * 544
                lane = slot % 8
                mem_copy(from_tensor(fold, dt.uint8, make_layout((64,)), offset=group + lane * 64), buf)
                repeated = from_tensor(fold, dt.uint32, make_layout((1,)), offset=group + 512 + lane * 4)
                scalar.vec_store_bypass(repeated.ptr(0), word)

    return scatter


def _cache_body(rows, folded, compressor, ratio, ring_pages, index64, flat64, ub_publish=False):
    import cannbotdsl as d
    from cannbotdsl import PIPE, Tensor, get_block_idx, get_subblock_id, is_aic, is_aiv
    from cannbotdsl import dtypes as dt
    from cannbotdsl.ops.sync import cube_pipe_barrier, vec_pipe_barrier

    project, norm, pack = _index_projection(), _index_norm(), _index_pack()
    scatter, encode = _index_write(folded), _compressed_write(rows)
    fused_publish = _index_norm_pack_write(folded) if ub_publish else None

    @d.jit
    def write(
        latent: Tensor,
        w: Tensor,
        gamma: Tensor,
        cos: Tensor,
        sin: Tensor,
        projection: Tensor,
        normalized: Tensor,
        keys: Tensor,
        key_scale: Tensor,
        slots: Tensor,
        flat: Tensor,
        out_keys: Tensor,
        out_scale: Tensor,
        fold: Tensor,
        kv: Tensor,
        key_pitch: dt.int64,
        scale_pitch: dt.int64,
        fold_pitch: dt.int64,
        cmp_pitch: dt.int64,
        eps: dt.float32,
        hidden: Tensor,
        cw: Tensor,
        scratch: Tensor,
        cg: Tensor,
        compressor_eps: dt.float32,
        meta: Tensor,
        ring: Tensor,
    ):
        latent_cube_ready = d.BlockSync("all_vec_to_cube", flag_id=STANDALONE_SOURCE_LATENT_CUBE_READY)
        latent_vec_ready = d.BlockSync("all_vec_to_vec", flag_id=STANDALONE_SOURCE_LATENT_VEC_READY)
        if d.const_expr(ratio == 2):
            compressor(hidden, cw, scratch, cg, meta, ring, latent, compressor_eps)
        else:
            compressor(hidden, cw, scratch, cg, latent, compressor_eps)
        cube_pipe_barrier(PIPE.ALL)
        vec_pipe_barrier(PIPE.ALL)
        if is_aiv():
            latent_cube_ready.arrive(PIPE.MTE3)
            latent_vec_ready.arrive(PIPE.MTE3)
            latent_vec_ready.wait(PIPE.S)
        d.onchip_rewind(reset_sync_id=False)
        ready = d.BlockSync("all_cube_to_vec", flag_id=STANDALONE_SOURCE_INDEX_READY)
        core = get_block_idx()
        if is_aic():
            if core < 2:
                project(latent, w, projection, latent_cube_ready)
            else:
                latent_cube_ready.wait(PIPE.S)
            ready.arrive(PIPE.FIXPIPE)
        if is_aiv():
            # The compressed and index pages are disjoint. AIV1 can encode
            # its long-KV row without waiting for the Indexer K projection.
            if core < 6 and get_subblock_id() == 1:
                encode(latent, cos, sin, flat, kv, cmp_pitch)
            ready.wait(PIPE.S)
            if core < 6 and get_subblock_id() == 0:
                if d.const_expr(ub_publish):
                    fused_publish(
                        projection,
                        gamma,
                        cos,
                        sin,
                        slots,
                        out_keys,
                        out_scale,
                        fold,
                        key_pitch,
                        scale_pitch,
                        fold_pitch,
                        eps,
                    )
                else:
                    norm(projection, gamma, cos, sin, normalized, eps)
                    vec_pipe_barrier(PIPE.ALL)
                    pack(normalized, keys, key_scale)
                    vec_pipe_barrier(PIPE.ALL)
                    scatter(keys, key_scale, slots, out_keys, out_scale, fold, key_pitch, scale_pitch, fold_pitch)

    spec = d.TensorSpec
    plane_widths = (
        rows * 64,
        rows * 4,
        (rows // 8) * 544 if folded else rows * 64,
        rows * 320,
    )
    planes = tuple(
        spec((d.Dim(f"{name}_PAGES"), size), dt.uint8, stride=(d.Dim(f"{name}_PITCH"), 1))
        for name, size in zip(("KEY", "SCALE", "FOLD", "CMP"), plane_widths, strict=True)
    )
    width = 512 * ratio
    prefix = (
        spec((6, 5120), dt.bfloat16),
        spec((width, 5120), dt.bfloat16),
        spec((6, width), dt.float32 if ratio == 2 else dt.bfloat16),
        spec((512,), dt.bfloat16),
    )
    state = (spec((5,), dt.int32), spec((d.Dim("RING_ROWS", min=32), 1024), dt.float32)) if ratio == 2 else (None, None)
    specs = (
        spec((6, 512), dt.bfloat16),
        spec((128, 512), dt.bfloat16),
        spec((128,), dt.bfloat16),
        spec((6, 64), dt.float32),
        spec((6, 64), dt.float32),
        spec((6, 128), dt.bfloat16),
        spec((6, 128), dt.bfloat16),
        spec((6, 64), dt.uint8),
        spec((6,), dt.uint32),
        spec((6, 2), dt.int64 if index64 else dt.int32),
        spec((6,), dt.int64 if flat64 else dt.int32),
        *planes,
        dt.int64,
        dt.int64,
        dt.int64,
        dt.int64,
        dt.float32,
        *prefix,
        dt.float32,
        *state,
    )
    return write, specs


@cache
def compile_source_cache(
    stride, rows, folded, ratio, ring_pages, index64, flat64, reindex_layout=None, ub_publish=False
):
    if stride in (6, 32) and not index64 and not flat64 and not ub_publish:
        from .._internal import ascendc

        tag = None
        if ratio == 2 and rows == 64 and not folded:
            if reindex_layout is None:
                tag = f"src_cache_c2_plain_s{stride}"
            elif reindex_layout[3] == torch.int64:
                tag = f"src_cache_c2_reidx_s{stride}"
        elif ratio == 1 and rows == 128 and folded and reindex_layout is None:
            tag = f"src_cache_c1_folded_s{stride}"
        if tag is not None:
            aot = ascendc.program(tag)
            if aot is not None:
                return aot
    import cannbotdsl as d
    from cannbotdsl import PIPE, Tensor, host, kernel
    from cannbotdsl import dtypes as dt
    from cannbotdsl.ops.sync import cube_pipe_barrier, vec_pipe_barrier

    from .c2_compress import compile_c1_compress, compile_c2_compress
    from .qkv_prelude import compile_qkv_prelude

    compressor = (
        compile_c2_compress(6, ring_pages, body_only=True) if ratio == 2 else compile_c1_compress(6, body_only=True)
    )
    write, specs = _cache_body(rows, folded, compressor, ratio, ring_pages, index64, flat64, ub_publish)
    project, prefix = compile_qkv_prelude(6, stride, False, indexed=True, body_only=True)
    reindex, reindex_specs = None, (None,) * 11
    if reindex_layout is not None:
        from .source_consumer import compile_source_consumer

        reindex, all_specs = compile_source_consumer(6, *reindex_layout, ratio=2, body_only=True)
        reindex_specs = all_specs[3:]

    @kernel(schedmode=1)
    def fused(
        x: Tensor,
        xs: Tensor,
        wa: Tensor,
        was: Tensor,
        qg: Tensor,
        kg: Tensor,
        wb: Tensor,
        wbs: Tensor,
        c: Tensor,
        s: Tensor,
        sws: Tensor,
        swc: Tensor,
        cs: Tensor,
        qsp: Tensor,
        qq: Tensor,
        qs: Tensor,
        qn: Tensor,
        qo: Tensor,
        gap: dt.int64,
        qe: dt.float32,
        ke: dt.float32,
        h: Tensor,
        iqw: Tensor,
        iqws: Tensor,
        iww: Tensor,
        wp: Tensor,
        iq: Tensor,
        isf: Tensor,
        iw: Tensor,
        latent: Tensor,
        w: Tensor,
        gamma: Tensor,
        cos: Tensor,
        sin: Tensor,
        kp: Tensor,
        knr: Tensor,
        keys: Tensor,
        sf: Tensor,
        slots: Tensor,
        flat: Tensor,
        out_key: Tensor,
        out_sf: Tensor,
        fold: Tensor,
        kv: Tensor,
        key_pitch: dt.int64,
        scale_pitch: dt.int64,
        fold_pitch: dt.int64,
        cmp_pitch: dt.int64,
        eps: dt.float32,
        hidden: Tensor,
        cw: Tensor,
        scratch: Tensor,
        cg: Tensor,
        comp_eps: dt.float32,
        meta: Tensor,
        ring: Tensor,
        index_k: Tensor,
        index_scale: Tensor,
        table: Tensor,
        pos: Tensor,
        cu: Tensor,
        used: Tensor,
        candidates: Tensor,
        residual: Tensor,
        scores: Tensor,
        topk: Tensor,
        lens: Tensor,
    ):
        project(
            x,
            xs,
            wa,
            was,
            qg,
            kg,
            wb,
            wbs,
            c,
            s,
            sws,
            swc,
            cs,
            qsp,
            qq,
            qs,
            qn,
            qo,
            gap,
            qe,
            ke,
            h,
            iqw,
            iqws,
            iww,
            wp,
            iq,
            isf,
            iw,
        )
        cube_pipe_barrier(PIPE.ALL)
        vec_pipe_barrier(PIPE.ALL)
        d.onchip_rewind(reset_sync_id=False)
        write(
            latent,
            w,
            gamma,
            cos,
            sin,
            kp,
            knr,
            keys,
            sf,
            slots,
            flat,
            out_key,
            out_sf,
            fold,
            kv,
            key_pitch,
            scale_pitch,
            fold_pitch,
            cmp_pitch,
            eps,
            hidden,
            cw,
            scratch,
            cg,
            comp_eps,
            meta,
            ring,
        )
        if d.const_expr(reindex is not None):
            cube_pipe_barrier(PIPE.ALL)
            vec_pipe_barrier(PIPE.ALL)
            d.global_sync_all()
            d.onchip_rewind(reset_sync_id=False)
            reindex(
                iq.view(192, 64),
                isf.view(192, 4),
                iw,
                index_k,
                index_scale,
                table,
                pos,
                cu,
                used,
                candidates,
                residual,
                scores,
                topk,
                lens,
            )

    @host
    def launch(
        x: Tensor,
        xs: Tensor,
        wa: Tensor,
        was: Tensor,
        qg: Tensor,
        kg: Tensor,
        wb: Tensor,
        wbs: Tensor,
        c: Tensor,
        s: Tensor,
        sws: Tensor,
        swc: Tensor,
        cs: Tensor,
        qsp: Tensor,
        qq: Tensor,
        qs: Tensor,
        qn: Tensor,
        qo: Tensor,
        gap: dt.int64,
        qe: dt.float32,
        ke: dt.float32,
        h: Tensor,
        iqw: Tensor,
        iqws: Tensor,
        iww: Tensor,
        wp: Tensor,
        iq: Tensor,
        isf: Tensor,
        iw: Tensor,
        latent: Tensor,
        w: Tensor,
        gamma: Tensor,
        cos: Tensor,
        sin: Tensor,
        kp: Tensor,
        knr: Tensor,
        keys: Tensor,
        sf: Tensor,
        slots: Tensor,
        flat: Tensor,
        out_key: Tensor,
        out_sf: Tensor,
        fold: Tensor,
        kv: Tensor,
        key_pitch: dt.int64,
        scale_pitch: dt.int64,
        fold_pitch: dt.int64,
        cmp_pitch: dt.int64,
        eps: dt.float32,
        hidden: Tensor,
        cw: Tensor,
        scratch: Tensor,
        cg: Tensor,
        comp_eps: dt.float32,
        meta: Tensor,
        ring: Tensor,
        index_k: Tensor = None,
        index_scale: Tensor = None,
        table: Tensor = None,
        pos: Tensor = None,
        cu: Tensor = None,
        used: Tensor = None,
        candidates: Tensor = None,
        residual: Tensor = None,
        scores: Tensor = None,
        topk: Tensor = None,
        lens: Tensor = None,
    ):
        fused[32](
            x,
            xs,
            wa,
            was,
            qg,
            kg,
            wb,
            wbs,
            c,
            s,
            sws,
            swc,
            cs,
            qsp,
            qq,
            qs,
            qn,
            qo,
            gap,
            qe,
            ke,
            h,
            iqw,
            iqws,
            iww,
            wp,
            iq,
            isf,
            iw,
            latent,
            w,
            gamma,
            cos,
            sin,
            kp,
            knr,
            keys,
            sf,
            slots,
            flat,
            out_key,
            out_sf,
            fold,
            kv,
            key_pitch,
            scale_pitch,
            fold_pitch,
            cmp_pitch,
            eps,
            hidden,
            cw,
            scratch,
            cg,
            comp_eps,
            meta,
            ring,
            index_k,
            index_scale,
            table,
            pos,
            cu,
            used,
            candidates,
            residual,
            scores,
            topk,
            lens,
        )

    return d.compile(launch, *prefix, *specs, *reindex_specs)


@cache
def compile_l20_source(stride: int, rows: int, folded: bool, index64: bool, flat64: bool, *, ub_publish: bool = True):
    """Return the short C1 SOURCE kernel with output publication at the tail.

    The caller provides the seven QLI tensors after the regular SOURCE
    arguments. Select only for six live rows with at most 512 visible tokens.
    """
    if stride in (6, 32) and rows == 128 and folded and not index64 and not flat64 and ub_publish:
        from .._internal import ascendc

        aot = ascendc.program(f"src_l20_short_s{stride}")
        if aot is not None:
            return aot
    import cannbotdsl as d
    from cannbotdsl import PIPE, Buffer, MemLoc, Tensor, host, kernel, mem_copy
    from cannbotdsl import dtypes as dt
    from cannbotdsl.ops.sync import cube_pipe_barrier, vec_pipe_barrier
    from cannbotdsl.tensor import make_layout

    from .c2_compress import compile_c1_compress
    from .qkv_prelude import compile_qkv_prelude

    compressor = compile_c1_compress(6, body_only=True)
    write, specs = _cache_body(rows, folded, compressor, 1, 0, index64, flat64, ub_publish)
    project, prefix = compile_qkv_prelude(6, stride, False, indexed=True, body_only=True)

    @kernel(schedmode=1)
    def fused(
        x: Tensor,
        xs: Tensor,
        wa: Tensor,
        was: Tensor,
        qg: Tensor,
        kg: Tensor,
        wb: Tensor,
        wbs: Tensor,
        c: Tensor,
        s: Tensor,
        sws: Tensor,
        swc: Tensor,
        cs: Tensor,
        qsp: Tensor,
        qq: Tensor,
        qs: Tensor,
        qn: Tensor,
        qo: Tensor,
        gap: dt.int64,
        qe: dt.float32,
        ke: dt.float32,
        h: Tensor,
        iqw: Tensor,
        iqws: Tensor,
        iww: Tensor,
        wp: Tensor,
        iq: Tensor,
        isf: Tensor,
        iw: Tensor,
        latent: Tensor,
        w: Tensor,
        gamma: Tensor,
        cos: Tensor,
        sin: Tensor,
        kp: Tensor,
        knr: Tensor,
        keys: Tensor,
        sf: Tensor,
        slots: Tensor,
        flat: Tensor,
        out_key: Tensor,
        out_sf: Tensor,
        fold: Tensor,
        kv: Tensor,
        key_pitch: dt.int64,
        scale_pitch: dt.int64,
        fold_pitch: dt.int64,
        cmp_pitch: dt.int64,
        eps: dt.float32,
        hidden: Tensor,
        cw: Tensor,
        scratch: Tensor,
        cg: Tensor,
        comp_eps: dt.float32,
        meta: Tensor,
        ring: Tensor,
        index_k: Tensor,
        index_scale: Tensor,
        table: Tensor,
        pos: Tensor,
        cu: Tensor,
        used: Tensor,
        candidates: Tensor,
        residual: Tensor,
        scores: Tensor,
        topk: Tensor,
        lens: Tensor,
        pp: Tensor,
        pu: Tensor,
        po: Tensor,
        pl: Tensor,
        pb: Tensor,
        pc: Tensor,
        pn: Tensor,
    ):
        project(
            x,
            xs,
            wa,
            was,
            qg,
            kg,
            wb,
            wbs,
            c,
            s,
            sws,
            swc,
            cs,
            qsp,
            qq,
            qs,
            qn,
            qo,
            gap,
            qe,
            ke,
            h,
            iqw,
            iqws,
            iww,
            wp,
            iq,
            isf,
            iw,
        )
        cube_pipe_barrier(PIPE.ALL)
        vec_pipe_barrier(PIPE.ALL)
        d.onchip_rewind(reset_sync_id=False)
        write(
            latent,
            w,
            gamma,
            cos,
            sin,
            kp,
            knr,
            keys,
            sf,
            slots,
            flat,
            out_key,
            out_sf,
            fold,
            kv,
            key_pitch,
            scale_pitch,
            fold_pitch,
            cmp_pitch,
            eps,
            hidden,
            cw,
            scratch,
            cg,
            comp_eps,
            meta,
            ring,
        )
        vec_pipe_barrier(PIPE.ALL)
        d.onchip_rewind(reset_sync_id=False)
        if d.is_aiv():
            bid = dt.int64(d.get_block_idx()) * 2 + dt.int64(d.get_subblock_id())
            if bid < 6:
                used_short = pu[0]
                n = dt.int32(bid)
                raw_visible = used_short - 5 + n
                visible = raw_visible if raw_visible > 0 else dt.int32(0)
                limit = dt.int32(pp[n] + 1)
                clipped = limit if limit < visible else visible
                finish = clipped if clipped > 0 else dt.int32(0)
                count = (visible + 7) // 8
                ids = Buffer(MemLoc.UB, dt.int32, make_layout((512,)))
                with d.vf(mode="simd"):
                    fm = d.reg.full_mask()
                    for t in range(8):
                        lane = d.reg.varange(t * 64, dt.int32)
                        keep = d.reg.vlts(lane, finish, mask=fm)
                        d.reg.vstore(ids, t * 64, d.reg.vselect(lane, d.reg.vdups(-1, dt.int32), cond_mask=keep), fm)
                mem_copy(po[n : n + 1, None], ids.reshape((1, 512)))
                d.scalar.vec_store_bypass(pl.ptr(n), finish)
                d.scalar.vec_store_bypass(pc.ptr(n), count)
            elif bid < 30:
                worker = bid - 6
                row = worker // 4
                chunk = worker % 4
                raw_visible = pu[0] - 5 + dt.int32(row)
                visible = raw_visible if raw_visible > 0 else dt.int32(0)
                blocks = Buffer(MemLoc.UB, dt.int32, make_layout((512,)))
                with d.vf(mode="simd"):
                    fm = d.reg.full_mask()
                    for t in range(8):
                        lane = d.reg.varange(chunk * 512 + t * 64, dt.int32)
                        keep = d.reg.vlts(lane, (visible + 7) // 8, mask=fm)
                        d.reg.vstore(blocks, t * 64, d.reg.vselect(lane, d.reg.vdups(-1, dt.int32), cond_mask=keep), fm)
                mem_copy(pb[row : row + 1, chunk * 512 : chunk * 512 + 512], blocks.reshape((1, 512)))
            elif bid < 38:
                j = (bid - 30) * 128
                zeros = Buffer(MemLoc.UB, dt.int32, make_layout((128,)))
                with d.vf(mode="simd"):
                    fm = d.reg.full_mask()
                    z = d.reg.vdups(0, dt.int32)
                    d.reg.vstore(zeros, 0, z, fm)
                    d.reg.vstore(zeros, 64, z, fm)
                mem_copy(pn[j : j + 128], zeros)
            vec_pipe_barrier(PIPE.MTE3)

    @host
    def launch(
        x: Tensor,
        xs: Tensor,
        wa: Tensor,
        was: Tensor,
        qg: Tensor,
        kg: Tensor,
        wb: Tensor,
        wbs: Tensor,
        c: Tensor,
        s: Tensor,
        sws: Tensor,
        swc: Tensor,
        cs: Tensor,
        qsp: Tensor,
        qq: Tensor,
        qs: Tensor,
        qn: Tensor,
        qo: Tensor,
        gap: dt.int64,
        qe: dt.float32,
        ke: dt.float32,
        h: Tensor,
        iqw: Tensor,
        iqws: Tensor,
        iww: Tensor,
        wp: Tensor,
        iq: Tensor,
        isf: Tensor,
        iw: Tensor,
        latent: Tensor,
        w: Tensor,
        gamma: Tensor,
        cos: Tensor,
        sin: Tensor,
        kp: Tensor,
        knr: Tensor,
        keys: Tensor,
        sf: Tensor,
        slots: Tensor,
        flat: Tensor,
        out_key: Tensor,
        out_sf: Tensor,
        fold: Tensor,
        kv: Tensor,
        key_pitch: dt.int64,
        scale_pitch: dt.int64,
        fold_pitch: dt.int64,
        cmp_pitch: dt.int64,
        eps: dt.float32,
        hidden: Tensor,
        cw: Tensor,
        scratch: Tensor,
        cg: Tensor,
        comp_eps: dt.float32,
        meta: Tensor,
        ring: Tensor,
        index_k: Tensor = None,
        index_scale: Tensor = None,
        table: Tensor = None,
        pos: Tensor = None,
        cu: Tensor = None,
        used: Tensor = None,
        candidates: Tensor = None,
        residual: Tensor = None,
        scores: Tensor = None,
        topk: Tensor = None,
        lens: Tensor = None,
        pp: Tensor = None,
        pu: Tensor = None,
        po: Tensor = None,
        pl: Tensor = None,
        pb: Tensor = None,
        pc: Tensor = None,
        pn: Tensor = None,
    ):
        fused[32](
            x,
            xs,
            wa,
            was,
            qg,
            kg,
            wb,
            wbs,
            c,
            s,
            sws,
            swc,
            cs,
            qsp,
            qq,
            qs,
            qn,
            qo,
            gap,
            qe,
            ke,
            h,
            iqw,
            iqws,
            iww,
            wp,
            iq,
            isf,
            iw,
            latent,
            w,
            gamma,
            cos,
            sin,
            kp,
            knr,
            keys,
            sf,
            slots,
            flat,
            out_key,
            out_sf,
            fold,
            kv,
            key_pitch,
            scale_pitch,
            fold_pitch,
            cmp_pitch,
            eps,
            hidden,
            cw,
            scratch,
            cg,
            comp_eps,
            meta,
            ring,
            index_k,
            index_scale,
            table,
            pos,
            cu,
            used,
            candidates,
            residual,
            scores,
            topk,
            lens,
            pp,
            pu,
            po,
            pl,
            pb,
            pc,
            pn,
        )

    spec = d.TensorSpec
    return d.compile(
        launch,
        *prefix,
        *specs,
        *((None,) * 11),
        spec((6,), dt.int64),
        spec((1,), dt.int32),
        spec((6, 512), dt.int32),
        spec((6,), dt.int32),
        spec((6, 2048), dt.int32),
        spec((6,), dt.int32),
        spec((1024,), dt.int32),
    )


def run_source_cache_publish(
    *args: torch.Tensor | int | float,
    projection_stride: int,
    cache_page_rows: int,
    folded: bool,
    ratio: int,
    ring_pages: int = 0,
    index64: bool = False,
    flat64: bool = False,
    reindex_layout: tuple | None = None,
    short_l20: bool = False,
    ub_publish: bool = True,
) -> None:
    """Publish a six-row source projection, compressed KV and index planes.

    For short L20, the caller must provide visibility for six active rows
    bounded by 512 before replay. It owns the candidate plan and all outputs.
    """
    if projection_stride not in (6, 32) or cache_page_rows <= 0 or ratio not in (1, 2):
        raise ValueError("Unsupported source projection layout")
    stream_grid(torch.npu.current_stream(), TRACK_F_GRID)
    if short_l20:
        if ratio != 1 or reindex_layout is not None:
            raise ValueError("The L20 publisher is a C1 short-graph specialization")
        program = compile_l20_source(
            projection_stride,
            cache_page_rows,
            folded,
            index64,
            flat64,
            ub_publish=ub_publish,
        )
    else:
        if ratio == 2 and ring_pages <= 0:
            raise ValueError("C2 publication requires a compressor ring")
        program = compile_source_cache(
            projection_stride,
            cache_page_rows,
            folded,
            ratio,
            ring_pages,
            index64,
            flat64,
            reindex_layout,
            ub_publish,
        )
    program(*args)
