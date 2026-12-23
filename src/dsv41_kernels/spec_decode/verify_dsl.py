# SPDX-License-Identifier: Apache-2.0
"""One-launch TP8 Verify for the five-draft-token counted path."""

from collections.abc import Callable
from typing import Any

from .._internal.core_grid import CoreGrid
from .._internal.programs import device_program
from ..comm.config import VERIFY_INBOX_OFFSET


@device_program
def compile_fused_verify(
    idx_int64: bool, stage_config: bool | tuple[int, ...] | None, tagged: bool, pause: int, grid: CoreGrid
) -> Callable[..., Any]:
    """Compile counted TP8 sampling with optional post-stage and a fixed wire protocol."""
    stage = bool(stage_config)
    if pause == 8:
        from .._internal import ascendc

        tag = f"verify_fused_{'i64' if idx_int64 else 'i32'}_{'staged' if stage else 'plain'}_{'tagged' if tagged else 'ring'}"
        aot = ascendc.program(tag, grid)
        if aot is not None:
            return aot
    inbox_offset = VERIFY_INBOX_OFFSET
    active_readers = 54 if stage else 16
    # The first 48 stats and six RNG owners define the reduction order.
    # At 56 AIVs, two RNG owners stage constants before computing their rows.
    # Workers 54/55 reset/count before the fence and 55 releases the next slot afterwards.
    workers = grid.num_aiv
    stage_base = 52 if workers == 56 else 54
    reset_owner, credit_owner, count_owner = (54, 55, 55) if workers == 56 else (58, 59, 63)
    m = 6
    with_counts = True
    stats_only = False
    import cannbotdsl as d
    from cannbotdsl import (
        PIPE,
        Buffer,
        Dim,
        MemLoc,
        Tensor,
        copy_options,
        get_block_idx,
        host,
        jit,
        kernel,
        mem_copy,
        scalar,
    )
    from cannbotdsl import (
        dtypes as dt,
    )
    from cannbotdsl.lang.constexpr import range_constexpr
    from cannbotdsl.lang.vf import vf
    from cannbotdsl.ops import reg
    from cannbotdsl.ops.sync import global_sync_all, vec_pipe_barrier
    from cannbotdsl.tensor import from_tensor, make_layout

    from ..comm.config import (
        ARRIVE_OFFSET,
        DATA_OFFSET,
        DONE_OFFSET,
        FLAG_ROW_BYTES,
        SLOT_BYTES,
        WINDOW_BYTES,
        slot_index,
    )
    from ..comm.ubmem_dsl import _counter, _gm_view, _peer_table, _poll_peers, _publish, _scalar_to_dma

    @jit
    def _philox32(seed, offset):
        k0, k1 = dt.uint32(seed), dt.uint32(seed >> 32)
        c0, c1, c2, c3 = offset, dt.uint32(0), dt.uint32(0), dt.uint32(0)
        for _ in range_constexpr(10):
            a = dt.uint64(c0) * dt.uint64(0xD2511F53)
            b = dt.uint64(c2) * dt.uint64(0xCD9E8D57)
            c0, c1, c2, c3 = dt.uint32(b >> 32) ^ c1 ^ k0, dt.uint32(b), dt.uint32(a >> 32) ^ c3 ^ k1, dt.uint32(a)
            k0 = k0 + dt.uint32(0x9E3779B9)
            k1 = k1 + dt.uint32(0xBB67AE85)
        return c0

    @jit
    def _murmur_word(h, word):
        k = word * dt.uint32(0xCC9E2D51)
        k = (k << 15) | (k >> 17)
        h = h ^ (k * dt.uint32(0x1B873593))
        return ((h << 13) | (h >> 19)) * dt.uint32(5) + dt.uint32(0xE6546B64)

    @jit
    def _tile_stats(tile, accum, field, width, proposed):
        with vf(mode="simd"):
            mask = reg.full_mask()
            neg = reg.vreinterpret(reg.vdups(dt.int32(-8388608), dtype=dt.int32), dt.float32)
            zero = reg.vdups(dt.float32(0.0), dtype=dt.float32)
            peaks, selected = neg, zero
            for i in range(0, 2048, 64):
                lane = reg.varange(dt.int32(i), dt.int32)
                valid = reg.vlts(lane, dt.int32(width), mask=mask)
                p = reg.vcast(reg.vload_unpack(tile, i, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=mask)
                p = reg.vselect(p, neg, cond_mask=valid)
                peaks = reg.vmax(peaks, p, mask=mask)
                match = reg.veqs(lane, dt.int32(proposed), mask=mask)
                own = reg.mask_and(match, valid, exec_mask=mask)
                selected = reg.vadd(selected, reg.vselect(p, zero, cond_mask=own), mask=mask)
            max_logit = reg.vdup(reg.vreduce_max(peaks, mask=mask), mask=mask)
            shift = reg.vselect(max_logit, zero, cond_mask=reg.vgt(max_logit, neg, mask=mask))
            total = zero
            for i in range(0, 2048, 64):
                lane = reg.varange(dt.int32(i), dt.int32)
                valid = reg.vlts(lane, dt.int32(width), mask=mask)
                p = reg.vcast(reg.vload_unpack(tile, i, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=mask)
                p = reg.vselect(p, neg, cond_mask=valid)
                e = reg.vexp(reg.vsub(p, shift, mask=mask), mask=mask)
                total = reg.vadd(total, reg.vdup(reg.vreduce_sum(e, mask=mask), mask=mask), mask=mask)
            reg.vstore_first(accum, field, max_logit)
            reg.vstore_first(accum, field + 1, total)
            reg.vstore_first(accum, field + 2, reg.vreduce_sum(selected, mask=mask))

    @jit
    def _put_word(dst, off, value, mark):
        word = dt.uint64(dt.uint32(value))
        halves = (word & dt.uint64(65535)) | ((word >> 16) << 32)
        scalar.vec_store_bypass(dst.ptr(off), mark | halves)

    @jit
    def _packet(src, encoded, gen):
        payload = from_tensor(src, dt.uint16, make_layout((128,)))
        with vf(mode="simd"):
            mask16 = reg.full_mask(elem_bits=16)
            tag16 = reg.vdups(dt.uint16(gen), dtype=dt.uint16)
            stamped, _ = reg.vinterleave(reg.vload(payload, 0), tag16)
            reg.vstore(encoded, 0, stamped, mask16)
        vec_pipe_barrier(PIPE.ALL)

    @jit
    def _stage_constants(b, qslots, qpad, qids, seqstart, otemp, oseeds, temp, seeds, req, mask_id):
        if b == stage_base:
            buf = Buffer(MemLoc.UB, dt.int32, make_layout((2048,)))
            with vf(mode="simd"):
                fm = reg.full_mask()
                neg = reg.vdups(dt.int32(-1), dtype=dt.int32)
                for j in range(0, 2048, 64):
                    reg.vstore(buf, j, neg, fm)
            vec_pipe_barrier(PIPE.ALL)
            slots = _gm_view(dt.int64(qslots), 2048, dt.int32)
            for j in range_constexpr(5, 16):
                scalar.vec_store_bypass(slots.ptr(j), dt.int32(-1))
            mem_copy(slots[16:2048], buf[:2032])
        elif b == stage_base + 1:
            buf1 = Buffer(MemLoc.UB, dt.int32, make_layout((512,)))
            with vf(mode="simd"):
                fm = reg.full_mask()
                ones = reg.vdups(dt.int32(16843009), dtype=dt.int32)
                for j in range(0, 512, 64):
                    reg.vstore(buf1, j, ones, fm)
            vec_pipe_barrier(PIPE.ALL)
            buf1[0] = dt.int32(0)
            buf1[1] = dt.int32(16843008)
            vec_pipe_barrier(PIPE.ALL)
            mem_copy(_gm_view(dt.int64(qpad), 512, dt.int32), buf1)
        elif b == stage_base + 2:
            scalar.vec_store_bypass(
                _gm_view(dt.int64(otemp), 4, dt.int32).ptr(req),
                scalar.load_bypass(_gm_view(dt.int64(temp), 4, dt.int32).ptr(req)),
            )
            scalar.vec_store_bypass(_gm_view(dt.int64(oseeds), 4, dt.int64).ptr(req), seeds[req])
        elif b == stage_base + 3:
            for j in range_constexpr(1, 5):
                scalar.vec_store_bypass(_gm_view(dt.int64(qids), 5, dt.int32).ptr(j), dt.int32(mask_id))
            scalar.vec_store_bypass(_gm_view(dt.int64(seqstart), 5, dt.int32).ptr(0), dt.int32(0))
            for j in range_constexpr(1, 5):
                scalar.vec_store_bypass(_gm_view(dt.int64(seqstart), 5, dt.int32).ptr(j), dt.int32(5))
        scalar.data_barrier(scope="gm")

    @jit
    def _stage_aux(b, aux0, aux1, aux2, staging):
        part = b - 6
        layer = part % 3
        row = part // 3
        src = dt.int64(aux0)
        if layer == 1:
            src = dt.int64(aux1)
        elif layer == 2:
            src = dt.int64(aux2)
        plane = Buffer(MemLoc.UB, dt.bfloat16, make_layout((5120,)))
        mem_copy(plane, _gm_view(src + row * 10240, 5120, dt.bfloat16))
        vec_pipe_barrier(PIPE.ALL)
        mem_copy(_gm_view(dt.int64(staging) + part * 10240, 5120, dt.bfloat16), plane)
        vec_pipe_barrier(PIPE.ALL)

    @jit
    def _stage_prefix(
        b,
        first,
        partial,
        req,
        summary,
        pos,
        blocks,
        cpos,
        cslots,
        qpos,
        qslots,
        sidx,
        spos,
        sreq,
        qlens,
        computed,
        history,
        total,
        bins,
        page_size,
        stride,
        pages,
        max_len,
        hist,
        bin_width,
    ):
        valid = first + 1 if partial == 0 else dt.int64(6)
        if b < 22:
            j = b - 16
            here = dt.int64(0)
            slot = dt.int64(-1)
            if j < valid:
                here = pos[j]
                page = dt.int64(
                    scalar.load_bypass(
                        _gm_view(dt.int64(blocks), 1 << 30, dt.int32).ptr(min(here // page_size, pages - 1))
                    )
                )
                if page != 0:
                    slot = page * stride + here % page_size
            scalar.vec_store_bypass(_gm_view(dt.int64(cpos), 6, dt.int64).ptr(j), here)
            scalar.vec_store_bypass(_gm_view(dt.int64(cslots), 6, dt.int32).ptr(j), dt.int32(slot))
        elif b < 27:
            j = b - 22
            base = pos[valid - 1] + 1
            here = base + j
            slot = dt.int64(-1)
            if here < max_len:
                page = dt.int64(
                    scalar.load_bypass(
                        _gm_view(dt.int64(blocks), 1 << 30, dt.int32).ptr(min(here // page_size, pages - 1))
                    )
                )
                if page != 0:
                    slot = page * stride + here % page_size
            scalar.vec_store_bypass(_gm_view(dt.int64(qslots), 5, dt.int32).ptr(j), dt.int32(slot))
            scalar.vec_store_bypass(_gm_view(dt.int64(qpos), 5, dt.int64).ptr(j), min(here, max_len - 1))
        elif b < 47:
            j = b - 27
            base = pos[valid - 1] + 1
            scalar.vec_store_bypass(_gm_view(dt.int64(sidx), 20, dt.int64).ptr(j), j if j < 5 else dt.int64(0))
            scalar.vec_store_bypass(
                _gm_view(dt.int64(spos), 20, dt.int64).ptr(j), base + j + 1 if j < 5 else dt.int64(0)
            )
            scalar.vec_store_bypass(_gm_view(dt.int64(sreq), 20, dt.int64).ptr(j), req if j < 5 else dt.int64(-1))
        elif b == 47:
            base = pos[valid - 1] + 1
            scalar.vec_store_bypass(
                _gm_view(dt.int64(qlens), 4, dt.int32).ptr(0), dt.int32(min(base + 5, max_len))
            )
            for j in range_constexpr(1, 4):
                scalar.vec_store_bypass(_gm_view(dt.int64(qlens), 4, dt.int32).ptr(j), dt.int32(0))
        elif b == 48:
            ptr = _gm_view(dt.int64(computed), 4, dt.int32).ptr(req)
            scalar.vec_store_bypass(ptr, scalar.load_bypass(ptr) + dt.int32(valid))
        elif b < 54:
            i = b - 49
            if partial == 0 and i < first:
                token = summary[i * 8 + 5]
                prior = dt.int64(scalar.load_bypass(_gm_view(dt.int64(total), 4, dt.int32).ptr(req)))
                scalar.vec_store_bypass(
                    _gm_view(dt.int64(history), 1 << 30, dt.int32).ptr(req * hist + prior + i), token
                )
                # Update one counter per distinct prefix token before the bonus.
                owner = dt.int32(1)
                count = dt.int32(0)
                for j in range_constexpr(5):
                    if j < first and summary[j * 8 + 5] == token:
                        count += dt.int32(1)
                        if j < i:
                            owner = dt.int32(0)
                if owner != 0:
                    ptr = _gm_view(dt.int64(bins), 1 << 30, dt.int32).ptr(req * bin_width + dt.int64(token))
                    scalar.vec_store_bypass(ptr, scalar.load_bypass(ptr) + count)
        scalar.data_barrier(scope="gm")

    @jit
    def _stage_bonus(partial, first, req, token, qids, last, total, history, bins, next_prefill, hist, bin_width):
        # Prefix updates, including an earlier occurrence of the bonus, are
        # visible after the second slot producer barrier.
        if partial == 0:
            t = _gm_view(dt.int64(total), 4, dt.int32).ptr(req)
            prior = dt.int64(scalar.load_bypass(t))
            ptr = _gm_view(dt.int64(bins), 1 << 30, dt.int32).ptr(req * bin_width + token)
            scalar.vec_store_bypass(ptr, scalar.load_bypass(ptr) + dt.int32(1))
            scalar.vec_store_bypass(_gm_view(dt.int64(last), 4, dt.int64).ptr(req), token)
            scalar.vec_store_bypass(
                _gm_view(dt.int64(history), 1 << 30, dt.int32).ptr(req * hist + prior + first), dt.int32(token)
            )
            scalar.vec_store_bypass(t, dt.int32(prior + first + 1))
            scalar.vec_store_bypass(_gm_view(dt.int64(qids), 5, dt.int32).ptr(0), dt.int32(token))
        else:
            anchor = scalar.load_bypass(_gm_view(dt.int64(next_prefill), 4, dt.int32).ptr(req))
            scalar.vec_store_bypass(_gm_view(dt.int64(qids), 5, dt.int32).ptr(0), anchor)

    @jit
    def _ring_stats(
        x, cache, s0, s1, idx, ids, order, pos, loc, prefill, seq, seeds, table, cu, counts, window, rank, area, b, req
    ):
        if b < m * 8:
            row, stripe = b // 8, b % 8
            start = stripe * 2048
            col = rank * 16160 + start
            proposed = dt.int64(ids[order[row + 1]]) - col if row < m - 1 else dt.int64(-1)
            width = dt.int64(2048) if stripe < 7 else dt.int64(1824)
            p_ub = Buffer(MemLoc.UB, dt.bfloat16, make_layout((2048,)))
            q_ub = Buffer(MemLoc.UB, dt.bfloat16, make_layout((2048,)))
            result = Buffer(MemLoc.UB, dt.float32, make_layout((8,)))
            if stripe < 7:
                mem_copy(p_ub, x[row : row + 1, start : start + 2048].reshape(2048))
                if row < m - 1:
                    mem_copy(q_ub, _gm_view(dt.int64(cache) + req * s0 + row * s1 + col * 2, 2048, dt.bfloat16))
            else:
                mem_copy(p_ub[:1824], x[row : row + 1, start : start + 1824].reshape(1824))
                if row < m - 1:
                    mem_copy(q_ub[:1824], _gm_view(dt.int64(cache) + req * s0 + row * s1 + col * 2, 1824, dt.bfloat16))
            vec_pipe_barrier(PIPE.ALL)
            _tile_stats(p_ub, result, 0, width, proposed)
            if row < m - 1:
                _tile_stats(q_ub, result, 3, width, proposed)
            else:
                with vf(mode="simd"):
                    zero = reg.vdups(dt.float32(0.0), dtype=dt.float32)
                    one = reg.vdups(dt.float32(1.0), dtype=dt.float32)
                    reg.vstore_first(result, 3, zero)
                    reg.vstore_first(result, 4, one)
                    reg.vstore_first(result, 5, zero)
            vec_pipe_barrier(PIPE.ALL)
            dst = from_tensor(window, dt.float32, make_layout((64,)), offset=area + row * 256)
            bits = from_tensor(result, dt.uint32, make_layout((8,)))
            raw = from_tensor(dst, dt.uint32, make_layout((64,)))
            for i in range_constexpr(6):
                scalar.vec_store_bypass(raw.ptr(i * 8 + stripe), bits[i])
        elif b < m * 9:
            row = b - m * 8
            here = dt.int32(pos[order[row]])
            token = dt.int32(-1)
            valid = False
            if row < m - 1:
                src = order[row + 1]
                token = dt.int32(ids[src])
                offset = loc[row + 1]
                valid = token >= 0 and not (offset > 0 and pos[src] - offset < prefill[req])
            seed = dt.uint64(seeds[req])
            mixed = _murmur_word(dt.uint32(0), dt.uint32(seed))
            mixed = _murmur_word(mixed, dt.uint32(seed >> 32))
            mixed = _murmur_word(mixed, dt.uint32(here + (1 << 29 if valid else 0)))
            first = _philox32(seed, dt.uint32(here))
            word = _philox32(dt.uint64(first), dt.uint32(0))
            folded = word ^ dt.uint32(0xFFFFFFFF) if word >= dt.uint32(0x80000000) else word
            rnd = Buffer(MemLoc.UB, dt.int32, make_layout((64,)))
            log_u = Buffer(MemLoc.UB, dt.float32, make_layout((64,)))
            rnd[0] = dt.int32(folded)
            vec_pipe_barrier(PIPE.ALL)
            with vf(mode="simd"):
                fm = reg.full_mask()
                x = reg.vcast(reg.vload_broadcast(rnd, 0), dt.float32, mask=fm)
                u = reg.vmuls(x, dt.float32(4.6566127342e-10), mask=fm)
                u = reg.vmaxs(u, dt.float32(4.6566127342e-10), mask=fm)
                reg.vstore_first(log_u, 0, reg.vlog(u, mask=fm))
            vec_pipe_barrier(PIPE.ALL)
            dst = from_tensor(window, dt.int32, make_layout((64,)), offset=area + row * 256)
            log_bits = from_tensor(log_u, dt.int32, make_layout((64,)))
            scalar.vec_store_bypass(dst.ptr(48), log_bits[0])
            scalar.vec_store_bypass(dst.ptr(49), dt.int32(mixed))
            scalar.vec_store_bypass(dst.ptr(50), dt.int32(1 if valid else 0))
            scalar.vec_store_bypass(dst.ptr(51), token)
        elif b == count_owner:
            if d.const_expr(with_counts):
                count = dt.int64(0)
                for i in range_constexpr(m - 1):
                    count += dt.int64(1 if table[req, i] != -1 else 0)
                available = dt.int64(cu[1] - cu[0] - 1)
                scalar.vec_store_bypass(counts.ptr(0), count)
                scalar.vec_store_bypass(counts.ptr(1), min(count, available))

    @jit
    def _tagged_stats(
        x,
        cache,
        s0,
        s1,
        idx,
        ids,
        order,
        pos,
        loc,
        prefill,
        seq,
        seeds,
        table,
        cu,
        counts,
        window,
        rank,
        area,
        b,
        req,
        mark,
    ):
        if b < m * 8:
            row, stripe = b // 8, b % 8
            start = stripe * 2048
            col = rank * 16160 + start
            proposed = dt.int64(ids[order[row + 1]]) - col if row < m - 1 else dt.int64(-1)
            width = dt.int64(2048) if stripe < 7 else dt.int64(1824)
            p_ub = Buffer(MemLoc.UB, dt.bfloat16, make_layout((2048,)))
            q_ub = Buffer(MemLoc.UB, dt.bfloat16, make_layout((2048,)))
            result = Buffer(MemLoc.UB, dt.float32, make_layout((64,)))
            if stripe < 7:
                mem_copy(p_ub, x[row : row + 1, start : start + 2048].reshape(2048))
                if row < m - 1:
                    mem_copy(q_ub, _gm_view(dt.int64(cache) + req * s0 + row * s1 + col * 2, 2048, dt.bfloat16))
            else:
                mem_copy(p_ub[:1824], x[row : row + 1, start : start + 1824].reshape(1824))
                if row < m - 1:
                    mem_copy(q_ub[:1824], _gm_view(dt.int64(cache) + req * s0 + row * s1 + col * 2, 1824, dt.bfloat16))
            vec_pipe_barrier(PIPE.ALL)
            _tile_stats(p_ub, result, 0, width, proposed)
            if row < m - 1:
                _tile_stats(q_ub, result, 3, width, proposed)
            else:
                with vf(mode="simd"):
                    zero = reg.vdups(dt.float32(0.0), dtype=dt.float32)
                    one = reg.vdups(dt.float32(1.0), dtype=dt.float32)
                    reg.vstore_first(result, 3, zero)
                    reg.vstore_first(result, 4, one)
                    reg.vstore_first(result, 5, zero)
            vec_pipe_barrier(PIPE.ALL)
            stat_tx = Buffer(MemLoc.UB, dt.uint16, make_layout((128,)))
            _packet(result, stat_tx, mark >> 16)
            encoded_stats = from_tensor(stat_tx, dt.uint32, make_layout((64,)))
            dst_stats = from_tensor(window, dt.uint32, make_layout((12,)), offset=area + row * 512 + stripe * 48)
            mem_copy(dst_stats, encoded_stats[:12], options=copy_options(l2_cache_ctl=4))
        elif b < m * 9:
            row = b - m * 8
            here = dt.int32(pos[order[row]])
            token = dt.int32(-1)
            valid = False
            if row < m - 1:
                src = order[row + 1]
                token = dt.int32(ids[src])
                offset = loc[row + 1]
                valid = token >= 0 and not (offset > 0 and pos[src] - offset < prefill[req])
            seed = dt.uint64(seeds[req])
            mixed = _murmur_word(dt.uint32(0), dt.uint32(seed))
            mixed = _murmur_word(mixed, dt.uint32(seed >> 32))
            mixed = _murmur_word(mixed, dt.uint32(here + (1 << 29 if valid else 0)))
            first = _philox32(seed, dt.uint32(here))
            word = _philox32(dt.uint64(first), dt.uint32(0))
            folded = word ^ dt.uint32(0xFFFFFFFF) if word >= dt.uint32(0x80000000) else word
            rnd = Buffer(MemLoc.UB, dt.int32, make_layout((64,)))
            log_u = Buffer(MemLoc.UB, dt.float32, make_layout((64,)))
            rnd[0] = dt.int32(folded)
            vec_pipe_barrier(PIPE.ALL)
            with vf(mode="simd"):
                fm = reg.full_mask()
                x = reg.vcast(reg.vload_broadcast(rnd, 0), dt.float32, mask=fm)
                u = reg.vmuls(x, dt.float32(4.6566127342e-10), mask=fm)
                u = reg.vmaxs(u, dt.float32(4.6566127342e-10), mask=fm)
                reg.vstore_first(log_u, 0, reg.vlog(u, mask=fm))
            vec_pipe_barrier(PIPE.ALL)
            dst = from_tensor(window, dt.uint64, make_layout((64,)), offset=area + row * 512)
            log_bits = from_tensor(log_u, dt.uint32, make_layout((64,)))
            _put_word(dst, 48, log_bits[0], mark)
            _put_word(dst, 49, dt.int32(mixed), mark)
            _put_word(dst, 50, dt.int32(1 if valid else 0), mark)
            _put_word(dst, 51, token, mark)
        elif b == count_owner:
            if d.const_expr(with_counts):
                count = dt.int64(0)
                for i in range_constexpr(m - 1):
                    count += dt.int64(1 if table[req, i] != -1 else 0)
                available = dt.int64(cu[1] - cu[0] - 1)
                scalar.vec_store_bypass(counts.ptr(0), count)
                scalar.vec_store_bypass(counts.ptr(1), min(count, available))

    @jit
    def _ring_body(
        x,
        cache,
        s0,
        s1,
        scratch,
        out,
        sizes,
        window,
        rank_id,
        idx,
        ids,
        order,
        pos,
        loc,
        prefill,
        seq,
        seeds,
        table,
        cu,
        counts,
        computed,
        last,
        bins,
        history,
        total,
        next_prefill,
        temp,
        blocks,
        aux0,
        aux1,
        aux2,
        qids,
        qpos,
        qstart,
        qlens,
        qslots,
        qpad,
        cpos,
        cslots,
        sidx,
        spos,
        sreq,
        otemp,
        oseeds,
        staging,
        mask_id=0,
        page_size=128,
        stride=128,
        pages=256,
        max_len=32768,
        hist=32768,
        bin_width=129280,
    ):
        b = dt.int64(get_block_idx())
        rank = dt.int64(rank_id)
        epoch = scalar.load_bypass(_counter(window).ptr(0))
        slot = slot_index(dt.int64(epoch))
        nxt = slot_index(slot + 1)
        first_area = DATA_OFFSET + slot * SLOT_BYTES
        # The first arrival also publishes invalidation of every second-round
        # word. A ring slot can contain arbitrary old untagged payloads.
        second_area = first_area + 2048
        generation = epoch & dt.uint64(65535)
        invalid = dt.uint32((generation ^ dt.uint64(65535)) << 16)
        if b == reset_owner:
            reset = Buffer(MemLoc.UB, dt.uint32, make_layout((128,)))
            with vf(mode="simd"):
                fm = reg.full_mask()
                nil = reg.vdups(invalid, dtype=dt.uint32)
                reg.vstore(reset, 0, nil, fm)
                reg.vstore(reset, 64, nil, fm)
            vec_pipe_barrier(PIPE.ALL)
            mem_copy(
                from_tensor(window, dt.uint32, make_layout((128,)), offset=second_area),
                reset,
                options=copy_options(l2_cache_ctl=4),
            )
            vec_pipe_barrier(PIPE.ALL)
        req = dt.int64(idx[0])
        partial = dt.int32(1 if seq[0] < prefill[req] else 0)
        if d.const_expr(stage):
            if b >= stage_base and b < stage_base + 4:
                _stage_constants(b, qslots, qpad, qids, qstart, otemp, oseeds, temp, seeds, req, mask_id)
        _ring_stats(
            x,
            cache,
            s0,
            s1,
            idx,
            ids,
            order,
            pos,
            loc,
            prefill,
            seq,
            seeds,
            table,
            cu,
            counts,
            window,
            rank,
            first_area,
            b,
            req,
        )
        vec_pipe_barrier(PIPE.ALL)
        if d.const_expr(not stats_only):
            global_sync_all()
            peers = Buffer(MemLoc.UB, dt.uint64, make_layout((8,)))
            mem_copy(from_tensor(peers, dt.uint32, make_layout((16,))), _peer_table(window))
            stat = Buffer(MemLoc.UB, dt.float32, make_layout((512,)))
            as_int = from_tensor(stat, dt.int32, make_layout((512,)))
            summary = Buffer(MemLoc.UB, dt.int32, make_layout((64,)))
            each = from_tensor(summary, dt.float32, make_layout((64,)))
            vec_pipe_barrier(PIPE.ALL)
            if b == 0:
                arr = ARRIVE_OFFSET + slot * FLAG_ROW_BYTES
                _publish(peers, rank, arr, epoch)
                _poll_peers(window, rank, arr, nxt, epoch, pause)
            global_sync_all()
            if d.const_expr(stage):
                if b >= 6 and b < 24:
                    _stage_aux(b, aux0, aux1, aux2, staging)
            # The six (or seven) row owners read all 64 tiles of one row.
            # The last four words come from rank zero, including the random prefix.
            if b < m:
                _scalar_to_dma()
                for j in range_constexpr(8):
                    source = _gm_view(dt.int64(peers[j]) + first_area + b * 256, 64, dt.float32)
                    mem_copy(stat[j * 64 : j * 64 + 64], source, options=copy_options(l2_cache_ctl=4))
                vec_pipe_barrier(PIPE.ALL)
                with vf(mode="simd"):
                    fm = reg.full_mask()
                    col = reg.varange(dt.int32(0), dt.int32)
                    off = reg.vadd(col, reg.vmuls(reg.vshr(col, 3, mask=fm), dt.int32(56), mask=fm), mask=fm)
                    base = reg.vreinterpret(off, dt.uint32)
                    zero = reg.vdups(dt.float32(0.0), dtype=dt.float32)
                    nil = reg.vdups(dt.int32(0), dtype=dt.int32)
                    neginf = reg.vreinterpret(reg.vdups(dt.int32(-8388608), dtype=dt.int32), dt.float32)
                    pm = reg.vgather(stat, reg.vadds(base, dt.uint32(0), mask=fm), mask=fm)
                    ps = reg.vgather(stat, reg.vadds(base, dt.uint32(8), mask=fm), mask=fm)
                    px = reg.vgather(stat, reg.vadds(base, dt.uint32(16), mask=fm), mask=fm)
                    mp = reg.vdup(reg.vreduce_max(pm, mask=fm), mask=fm)
                    mp = reg.vselect(mp, zero, cond_mask=reg.vgt(mp, neginf, mask=fm))
                    total_p = reg.vreduce_sum(reg.vmul(ps, reg.vexp_sub(pm, mp, mask=fm), mask=fm), mask=fm)
                    lp = reg.vadd(mp, reg.vlog(reg.vdup(total_p, mask=fm), mask=fm), mask=fm)
                    vp = reg.vsub(reg.vdup(reg.vreduce_sum(px, mask=fm), mask=fm), lp, mask=fm)
                    qm = reg.vgather(stat, reg.vadds(base, dt.uint32(24), mask=fm), mask=fm)
                    qs = reg.vgather(stat, reg.vadds(base, dt.uint32(32), mask=fm), mask=fm)
                    qx = reg.vgather(stat, reg.vadds(base, dt.uint32(40), mask=fm), mask=fm)
                    mq = reg.vdup(reg.vreduce_max(qm, mask=fm), mask=fm)
                    mq = reg.vselect(mq, zero, cond_mask=reg.vgt(mq, neginf, mask=fm))
                    total_q = reg.vreduce_sum(reg.vmul(qs, reg.vexp_sub(qm, mq, mask=fm), mask=fm), mask=fm)
                    lq = reg.vadd(mq, reg.vlog(reg.vdup(total_q, mask=fm), mask=fm), mask=fm)
                    vq = reg.vsub(reg.vdup(reg.vreduce_sum(qx, mask=fm), mask=fm), lq, mask=fm)
                    valid = reg.vload_broadcast(as_int, 50)
                    ratio = reg.vadd(reg.vload_broadcast(stat, 48), vq, mask=fm)
                    take = reg.vselect(valid, nil, cond_mask=reg.vgt(vp, ratio, mask=fm))
                    reg.vstore_first(summary, 0, take)
                    reg.vstore_first(each, 1, lp)
                    reg.vstore_first(each, 2, lq)
                    reg.vstore_first(summary, 3, valid)
                    reg.vstore_first(summary, 4, reg.vload_broadcast(as_int, 49))
                    reg.vstore_first(summary, 5, reg.vload_broadcast(as_int, 51))
                vec_pipe_barrier(PIPE.ALL)
                mem_copy(scratch[b * 8 : b * 8 + 8], summary[:8], options=copy_options(l2_cache_ctl=1))
                vec_pipe_barrier(PIPE.ALL)
            global_sync_all()
            # Keep the second ring credit and epoch increment. Slot nxt
            # no longer contains any data. The first slot remains owned
            # until every 16-bit half of every result has been consumed.
            if b == credit_owner:
                second = epoch + dt.uint64(1)
                arr2 = ARRIVE_OFFSET + nxt * FLAG_ROW_BYTES
                _publish(peers, rank, arr2, second)
                _poll_peers(window, rank, arr2, slot_index(nxt + 1), second, pause)
                _publish(peers, rank, DONE_OFFSET + nxt * FLAG_ROW_BYTES, second)
            top = Buffer(MemLoc.UB, dt.float32, make_layout((256,)))
            first = dt.int64(m - 1)
            if b < active_readers:
                _scalar_to_dma()
                mem_copy(summary, scratch[:64], options=copy_options(l2_cache_ctl=2))
                vec_pipe_barrier(PIPE.ALL)
                first = dt.int64(m - 1)
                for i in range_constexpr(m - 1):
                    if summary[(m - 2 - i) * 8] == 0:
                        first = dt.int64(m - 2 - i)
                if d.const_expr(stage):
                    if b >= 16:
                        _stage_prefix(
                            b,
                            first,
                            partial,
                            req,
                            summary,
                            pos,
                            blocks,
                            cpos,
                            cslots,
                            qpos,
                            qslots,
                            sidx,
                            spos,
                            sreq,
                            qlens,
                            computed,
                            history,
                            total,
                            bins,
                            page_size,
                            stride,
                            pages,
                            max_len,
                            hist,
                            bin_width,
                        )
            if b < 16:
                lp0 = each[first * 8 + 1]
                lq0 = each[first * 8 + 2]
                residual = summary[first * 8 + 3]
                prefix = summary[first * 8 + 4]
                # Exactly one 1024-token stripe per AIV. Last stripe has 800 tokens.
                pbuf = Buffer(MemLoc.UB, dt.bfloat16, make_layout((1024,)))
                qbuf = Buffer(MemLoc.UB, dt.bfloat16, make_layout((1024,)))
                start = b * 1024
                glob = start + rank * 16160
                count = dt.int64(1024) if b < 15 else dt.int64(800)
                _scalar_to_dma()
                row = from_tensor(x, dt.bfloat16, make_layout((16160,)), offset=first * 32320)
                mem_copy(pbuf[:count], row[start : start + count])
                if residual != 0:
                    ptr = dt.int64(cache) + dt.int64(req) * s0 + first * s1 + glob * 2
                    mem_copy(qbuf[:count], _gm_view(ptr, 1024, dt.bfloat16)[:count])
                vec_pipe_barrier(PIPE.ALL)
                with vf(mode="simd"):
                    fm = reg.full_mask()
                    neg = reg.vreinterpret(reg.vdups(dt.int32(-8388608), dtype=dt.int32), dt.float32)
                    huge = reg.vdups(dt.float32(129280.0), dtype=dt.float32)
                    zero = reg.vdups(dt.float32(0.0), dtype=dt.float32)
                    init = reg.vreinterpret(reg.vdups(prefix, dtype=dt.int32), dt.uint32)
                    # Match the original leftmost tie even when every score in
                    # the stripe is -inf, including a completely masked bonus row.
                    lane0 = reg.vcast(reg.varange(dt.int32(glob), dt.int32), dt.float32, mask=fm)
                    reg.vstore(top, 0, neg, fm)
                    reg.vstore(top, 64, lane0, fm)
                    reg.vstore(top, 128, neg, fm)
                    reg.vstore(top, 192, lane0, fm)
                    reg.vmem_bar(mode="vst_vld")
                    for k in range(0, 1024, 64):
                        lane = reg.varange(dt.int32(k), dt.int32)
                        good = reg.vlts(lane, dt.int32(count), mask=fm)
                        col = reg.vadds(lane, dt.int32(glob), mask=fm)
                        pf = reg.vcast(
                            reg.vload_unpack(pbuf, k, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=fm
                        )
                        p = reg.vselect(pf, neg, cond_mask=good)
                        logit = p
                        if residual != 0:
                            q = reg.vcast(
                                reg.vload_unpack(qbuf, k, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=fm
                            )
                            px = reg.vexp_sub(p, reg.vdups(lp0, dtype=dt.float32), mask=fm)
                            qx = reg.vexp_sub(q, reg.vdups(lq0, dtype=dt.float32), mask=fm)
                            mass = reg.vsub(px, qx, mask=fm)
                            logit = reg.vselect(
                                reg.vlog(reg.vmax(mass, zero, mask=fm), mask=fm),
                                neg,
                                cond_mask=reg.vgt(mass, zero, mask=fm),
                            )
                        # vLLM murmur3_uniform32, retaining all 32 bits near u=0.
                        key = reg.vmuls(reg.vreinterpret(col, dt.uint32), dt.uint32(0xCC9E2D51), mask=fm)
                        key = reg.vbitwise_or(reg.vshl(key, 15, mask=fm), reg.vshr(key, 17, mask=fm), mask=fm)
                        h = reg.vbitwise_xor(init, reg.vmuls(key, dt.uint32(0x1B873593), mask=fm), mask=fm)
                        h = reg.vbitwise_or(reg.vshl(h, 13, mask=fm), reg.vshr(h, 19, mask=fm), mask=fm)
                        h = reg.vadds(reg.vmuls(h, dt.uint32(5), mask=fm), dt.uint32(0xE6546B64), mask=fm)
                        h = reg.vbitwise_xor(h, reg.vdups(dt.uint32(16), dtype=dt.uint32), mask=fm)
                        h = reg.vbitwise_xor(h, reg.vshr(h, 16, mask=fm), mask=fm)
                        h = reg.vmuls(h, dt.uint32(0x85EBCA6B), mask=fm)
                        h = reg.vbitwise_xor(h, reg.vshr(h, 13, mask=fm), mask=fm)
                        h = reg.vmuls(h, dt.uint32(0xC2B2AE35), mask=fm)
                        h = reg.vbitwise_xor(h, reg.vshr(h, 16, mask=fm), mask=fm)
                        high = reg.vreinterpret(reg.vshr(h, 16, mask=fm), dt.int32)
                        low = reg.vreinterpret(
                            reg.vbitwise_and(h, reg.vdups(dt.uint32(65535), dtype=dt.uint32), mask=fm), dt.int32
                        )
                        hi = reg.vmuls(reg.vcast(high, dt.float32, mask=fm), dt.float32(1.52587890625e-05), mask=fm)
                        lo = reg.vadds(reg.vcast(low, dt.float32, mask=fm), dt.float32(0.5), mask=fm)
                        u = reg.vadd(hi, reg.vmuls(lo, dt.float32(2.3283064365386963e-10), mask=fm), mask=fm)
                        poly = reg.vdups(dt.float32(0.125), dtype=dt.float32)
                        for t in range_constexpr(7):
                            poly = reg.vadds(reg.vmul(poly, u, mask=fm), dt.float32(1.0 / (7 - t)), mask=fm)
                        direct = reg.vsub(reg.vdups(dt.float32(1.0), dtype=dt.float32), u, mask=fm)
                        direct = reg.vsub(
                            zero,
                            reg.vlog(reg.vmaxs(direct, dt.float32(5.960464477539063e-08), mask=fm), mask=fm),
                            mask=fm,
                        )
                        race = reg.vselect(
                            reg.vmul(u, poly, mask=fm), direct, cond_mask=reg.vlts(u, dt.float32(0.25), mask=fm)
                        )
                        score = reg.vselect(reg.vsub(logit, reg.vlog(race, mask=fm), mask=fm), neg, cond_mask=good)
                        tid = reg.vcast(col, dt.float32, mask=fm)
                        old0 = reg.vload(top, 0)
                        gt0 = reg.vgt(score, old0, mask=fm)
                        reg.vstore(top, 0, reg.vselect(score, old0, cond_mask=gt0), fm)
                        reg.vstore(top, 64, reg.vselect(tid, reg.vload(top, 64), cond_mask=gt0), fm)
                        old1 = reg.vload(top, 128)
                        gt1 = reg.vgt(p, old1, mask=fm)
                        reg.vstore(top, 128, reg.vselect(p, old1, cond_mask=gt1), fm)
                        reg.vstore(top, 192, reg.vselect(tid, reg.vload(top, 192), cond_mask=gt1), fm)
                        reg.vmem_bar(mode="vst_vld")
                    for j in range_constexpr(2):
                        vals = reg.vload(top, j * 128)
                        peak = reg.vdup(reg.vreduce_max(vals, mask=fm), mask=fm)
                        ids = reg.vselect(reg.vload(top, j * 128 + 64), huge, cond_mask=reg.veq(vals, peak, mask=fm))
                        reg.vstore_first(stat, 2 * j, peak)
                        reg.vstore_first(stat, 2 * j + 1, reg.vreduce_min(ids, mask=fm))
                vec_pipe_barrier(PIPE.ALL)
                pairs = from_tensor(window, dt.uint64, make_layout((64,)), offset=second_area)
                halves = from_tensor(stat, dt.uint32, make_layout((512,)))
                # Independently self-validating 32-bit halves survive a torn
                # 64-bit observation without sacrificing any FP32 or ID bits.
                stamp = (generation << 16) | (generation << 48)
                for j in range_constexpr(4):
                    word = dt.uint64(halves[j])
                    tagged = stamp | (word & dt.uint64(65535)) | ((word >> 16) << 32)
                    scalar.vec_store_bypass(pairs.ptr(j * 16 + b), tagged)
                scalar.data_barrier(scope="gm")
            global_sync_all()
            if b == 0:
                wire = Buffer(MemLoc.UB, dt.uint32, make_layout((1024,)))
                packet = from_tensor(wire, dt.uint16, make_layout((2048,)))
                payload = from_tensor(stat, dt.uint16, make_layout((1024,)))
                status = Buffer(MemLoc.UB, dt.uint16, make_layout((16,)))
                bad = dt.int32(1)
                # Consume only the exact UB snapshot whose tags we checked.
                # The final DONE still protects it from a fast writer.
                while bad != 0:
                    _scalar_to_dma()
                    for j in range_constexpr(8):
                        src = _gm_view(dt.int64(peers[j]) + second_area, 128, dt.uint32)
                        mem_copy(wire[j * 128 : j * 128 + 128], src, options=copy_options(l2_cache_ctl=4))
                    vec_pipe_barrier(PIPE.ALL)
                    with vf(mode="simd"):
                        mask = reg.full_mask(elem_bits=16)
                        match = reg.vdups(dt.uint16(generation), dtype=dt.uint16)
                        err = reg.vdups(dt.uint16(0), dtype=dt.uint16)
                        for j in range_constexpr(8):
                            lo, hi = reg.vdeinterleave(reg.vload(packet, j * 256), reg.vload(packet, j * 256 + 128))
                            err = reg.vbitwise_or(err, reg.vbitwise_xor(hi, match, mask=mask), mask=mask)
                            reg.vstore(payload, j * 128, lo, mask)
                        reg.vstore_first(status, 0, reg.vreduce_max(err, mask=mask))
                    vec_pipe_barrier(PIPE.ALL)
                    scalar.data_barrier(scope="ub")
                    bad = dt.int32(status[0])
                # Compare the two halves lane-wise and resolve true ties by ID.
                with vf(mode="simd"):
                    fm = reg.full_mask()
                    lane = reg.varange(dt.int32(0), dt.int32)
                    key = reg.vadd(lane, reg.vmuls(reg.vshr(lane, 4, mask=fm), dt.int32(48), mask=fm), mask=fm)
                    ix = reg.vreinterpret(key, dt.uint32)
                    huge = reg.vdups(dt.float32(129280.0), dtype=dt.float32)
                    for j in range_constexpr(2):
                        a = reg.vgather(stat, reg.vadds(ix, dt.uint32(j * 32), mask=fm), mask=fm)
                        c = reg.vgather(stat, reg.vadds(ix, dt.uint32(j * 32 + 256), mask=fm), mask=fm)
                        ai = reg.vgather(stat, reg.vadds(ix, dt.uint32(j * 32 + 16), mask=fm), mask=fm)
                        ci = reg.vgather(stat, reg.vadds(ix, dt.uint32(j * 32 + 272), mask=fm), mask=fm)
                        best = reg.vdup(reg.vreduce_max(reg.vmax(a, c, mask=fm), mask=fm), mask=fm)
                        topa = reg.vselect(ai, huge, cond_mask=reg.veq(best, a, mask=fm))
                        topc = reg.vselect(ci, huge, cond_mask=reg.veq(best, c, mask=fm))
                        win = reg.vreduce_min(reg.vmin(topa, topc, mask=fm), mask=fm)
                        reg.vstore_first(top, j * 2, best)
                        reg.vstore_first(top, j * 2 + 1, win)
                vec_pipe_barrier(PIPE.ALL)
                bits = from_tensor(top, dt.int32, make_layout((256,)))
                token = dt.int64(top[1]) if bits[0] != -8388608 else dt.int64(top[3])
                for i in range_constexpr(m - 1):
                    if i < first:
                        scalar.vec_store_bypass(out.ptr(i), dt.int64(summary[i * 8 + 5]))
                scalar.vec_store_bypass(out.ptr(first), token)
                scalar.vec_store_bypass(sizes.ptr(0), dt.int32(first + 1) if partial == 0 else dt.int32(0))
                scalar.vec_store_bypass(sizes.ptr(1), dt.int32(m - 1 - first) if partial == 0 else dt.int32(0))
                if d.const_expr(stage):
                    _stage_bonus(partial, first, req, token, qids, last, total, history, bins, next_prefill, hist, bin_width)
                _publish(peers, rank, DONE_OFFSET + slot * FLAG_ROW_BYTES, epoch)
                scalar.vec_store_bypass(_counter(window).ptr(0), epoch + dt.uint64(2))
                scalar.data_barrier(scope="gm")

    @jit
    def _tagged_body(
        x,
        cache,
        s0,
        s1,
        scratch,
        out,
        sizes,
        window,
        rank_id,
        idx,
        ids,
        order,
        pos,
        loc,
        prefill,
        seq,
        seeds,
        table,
        cu,
        counts,
        computed,
        last,
        bins,
        history,
        total,
        next_prefill,
        temp,
        blocks,
        aux0,
        aux1,
        aux2,
        qids,
        qpos,
        qstart,
        qlens,
        qslots,
        qpad,
        cpos,
        cslots,
        sidx,
        spos,
        sreq,
        otemp,
        oseeds,
        staging,
        mask_id=0,
        page_size=128,
        stride=128,
        pages=256,
        max_len=32768,
        hist=32768,
        bin_width=129280,
    ):
        b = dt.int64(get_block_idx())
        rank = dt.int64(rank_id)
        # A separate counter and two local banks in OPT-62's zero-filled
        # private window. The public ring is neither read nor advanced.
        counter = from_tensor(window, dt.uint64, make_layout((1,)), offset=inbox_offset).ptr(0)
        epoch = scalar.load_bypass(counter)
        generation = ((epoch >> 1) + dt.uint64(1)) & dt.uint64(65535)
        first_area = inbox_offset + 4096 + dt.int64(epoch & dt.uint64(1)) * 4096
        second_area = first_area + 3072
        mark = (generation << 16) | (generation << 48)
        req = dt.int64(idx[0])
        partial = dt.int32(1 if seq[0] < prefill[req] else 0)
        if d.const_expr(stage):
            if b >= stage_base and b < stage_base + 4:
                _stage_constants(b, qslots, qpad, qids, qstart, otemp, oseeds, temp, seeds, req, mask_id)
        _tagged_stats(
            x,
            cache,
            s0,
            s1,
            idx,
            ids,
            order,
            pos,
            loc,
            prefill,
            seq,
            seeds,
            table,
            cu,
            counts,
            window,
            rank,
            first_area,
            b,
            req,
            mark,
        )
        vec_pipe_barrier(PIPE.ALL)
        scalar.data_barrier(scope="gm")
        if d.const_expr(not stats_only):
            peers = Buffer(MemLoc.UB, dt.uint64, make_layout((8,)))
            mem_copy(from_tensor(peers, dt.uint32, make_layout((16,))), _peer_table(window))
            stat = Buffer(MemLoc.UB, dt.float32, make_layout((512,)))
            as_int = from_tensor(stat, dt.int32, make_layout((512,)))
            summary = Buffer(MemLoc.UB, dt.int32, make_layout((64,)))
            each = from_tensor(summary, dt.float32, make_layout((64,)))
            vec_pipe_barrier(PIPE.ALL)
            if d.const_expr(stage):
                if b >= 6 and b < 24:
                    _stage_aux(b, aux0, aux1, aux2, staging)
            # Each of the six owners pulls all eight ranks in the original
            # order. The first 52 FP32 words occupy 104 stamped halfwords.
            if b < m:
                raw_stat = Buffer(MemLoc.UB, dt.uint32, make_layout((1024,)))
                packed = from_tensor(raw_stat, dt.uint16, make_layout((2048,)))
                expanded = from_tensor(stat, dt.uint16, make_layout((1024,)))
                failures = Buffer(MemLoc.UB, dt.uint16, make_layout((16,)))
                pending = dt.int32(1)
                while pending != 0:
                    _scalar_to_dma()
                    for j in range_constexpr(8):
                        src = _gm_view(dt.int64(peers[j]) + first_area + b * 512, 128, dt.uint32)
                        mem_copy(raw_stat[j * 128 : j * 128 + 128], src, options=copy_options(l2_cache_ctl=4))
                    vec_pipe_barrier(PIPE.ALL)
                    with vf(mode="simd"):
                        all16 = reg.full_mask(elem_bits=16)
                        active16, _ = reg.update_mask(104, elem_bits=16)
                        want = reg.vdups(dt.uint16(generation), dtype=dt.uint16)
                        mismatch = reg.vdups(dt.uint16(0), dtype=dt.uint16)
                        for j in range_constexpr(8):
                            lo16, hi16 = reg.vdeinterleave(reg.vload(packed, j * 256), reg.vload(packed, j * 256 + 128))
                            mismatch = reg.vbitwise_or(mismatch, reg.vbitwise_xor(hi16, want, mask=all16), mask=all16)
                            reg.vstore(expanded, j * 128, lo16, all16)
                        reg.vstore_first(failures, 0, reg.vreduce_max(mismatch, mask=active16))
                    vec_pipe_barrier(PIPE.ALL)
                    scalar.data_barrier(scope="ub")
                    pending = dt.int32(failures[0])

                with vf(mode="simd"):
                    fm = reg.full_mask()
                    col = reg.varange(dt.int32(0), dt.int32)
                    off = reg.vadd(
                        reg.vmuls(col, dt.int32(6), mask=fm),
                        reg.vmuls(reg.vshr(col, 3, mask=fm), dt.int32(16), mask=fm),
                        mask=fm,
                    )
                    base = reg.vreinterpret(off, dt.uint32)
                    zero = reg.vdups(dt.float32(0.0), dtype=dt.float32)
                    nil = reg.vdups(dt.int32(0), dtype=dt.int32)
                    neginf = reg.vreinterpret(reg.vdups(dt.int32(-8388608), dtype=dt.int32), dt.float32)
                    pm = reg.vgather(stat, reg.vadds(base, dt.uint32(0), mask=fm), mask=fm)
                    ps = reg.vgather(stat, reg.vadds(base, dt.uint32(1), mask=fm), mask=fm)
                    px = reg.vgather(stat, reg.vadds(base, dt.uint32(2), mask=fm), mask=fm)
                    mp = reg.vdup(reg.vreduce_max(pm, mask=fm), mask=fm)
                    mp = reg.vselect(mp, zero, cond_mask=reg.vgt(mp, neginf, mask=fm))
                    total_p = reg.vreduce_sum(reg.vmul(ps, reg.vexp_sub(pm, mp, mask=fm), mask=fm), mask=fm)
                    lp = reg.vadd(mp, reg.vlog(reg.vdup(total_p, mask=fm), mask=fm), mask=fm)
                    vp = reg.vsub(reg.vdup(reg.vreduce_sum(px, mask=fm), mask=fm), lp, mask=fm)
                    qm = reg.vgather(stat, reg.vadds(base, dt.uint32(3), mask=fm), mask=fm)
                    qs = reg.vgather(stat, reg.vadds(base, dt.uint32(4), mask=fm), mask=fm)
                    qx = reg.vgather(stat, reg.vadds(base, dt.uint32(5), mask=fm), mask=fm)
                    mq = reg.vdup(reg.vreduce_max(qm, mask=fm), mask=fm)
                    mq = reg.vselect(mq, zero, cond_mask=reg.vgt(mq, neginf, mask=fm))
                    total_q = reg.vreduce_sum(reg.vmul(qs, reg.vexp_sub(qm, mq, mask=fm), mask=fm), mask=fm)
                    lq = reg.vadd(mq, reg.vlog(reg.vdup(total_q, mask=fm), mask=fm), mask=fm)
                    vq = reg.vsub(reg.vdup(reg.vreduce_sum(qx, mask=fm), mask=fm), lq, mask=fm)
                    valid = reg.vload_broadcast(as_int, 50)
                    ratio = reg.vadd(reg.vload_broadcast(stat, 48), vq, mask=fm)
                    take = reg.vselect(valid, nil, cond_mask=reg.vgt(vp, ratio, mask=fm))
                    reg.vstore_first(summary, 0, take)
                    reg.vstore_first(each, 1, lp)
                    reg.vstore_first(each, 2, lq)
                    reg.vstore_first(summary, 3, valid)
                    reg.vstore_first(summary, 4, reg.vload_broadcast(as_int, 49))
                    reg.vstore_first(summary, 5, reg.vload_broadcast(as_int, 51))
                vec_pipe_barrier(PIPE.ALL)
                mem_copy(scratch[b * 8 : b * 8 + 8], summary[:8], options=copy_options(l2_cache_ctl=1))
                vec_pipe_barrier(PIPE.ALL)
            global_sync_all()
            top = Buffer(MemLoc.UB, dt.float32, make_layout((256,)))
            first = dt.int64(m - 1)
            if b < active_readers:
                _scalar_to_dma()
                mem_copy(summary, scratch[:64], options=copy_options(l2_cache_ctl=2))
                vec_pipe_barrier(PIPE.ALL)
                first = dt.int64(m - 1)
                for i in range_constexpr(m - 1):
                    if summary[(m - 2 - i) * 8] == 0:
                        first = dt.int64(m - 2 - i)
                if d.const_expr(stage):
                    if b >= 16:
                        _stage_prefix(
                            b,
                            first,
                            partial,
                            req,
                            summary,
                            pos,
                            blocks,
                            cpos,
                            cslots,
                            qpos,
                            qslots,
                            sidx,
                            spos,
                            sreq,
                            qlens,
                            computed,
                            history,
                            total,
                            bins,
                            page_size,
                            stride,
                            pages,
                            max_len,
                            hist,
                            bin_width,
                        )
            if b < 16:
                lp0 = each[first * 8 + 1]
                lq0 = each[first * 8 + 2]
                residual = summary[first * 8 + 3]
                prefix = summary[first * 8 + 4]
                # Exactly one 1024-token stripe per AIV. Last stripe has 800 tokens.
                pbuf = Buffer(MemLoc.UB, dt.bfloat16, make_layout((1024,)))
                qbuf = Buffer(MemLoc.UB, dt.bfloat16, make_layout((1024,)))
                start = b * 1024
                glob = start + rank * 16160
                count = dt.int64(1024) if b < 15 else dt.int64(800)
                _scalar_to_dma()
                row = from_tensor(x, dt.bfloat16, make_layout((16160,)), offset=first * 32320)
                mem_copy(pbuf[:count], row[start : start + count])
                if residual != 0:
                    ptr = dt.int64(cache) + dt.int64(req) * s0 + first * s1 + glob * 2
                    mem_copy(qbuf[:count], _gm_view(ptr, 1024, dt.bfloat16)[:count])
                vec_pipe_barrier(PIPE.ALL)
                with vf(mode="simd"):
                    fm = reg.full_mask()
                    neg = reg.vreinterpret(reg.vdups(dt.int32(-8388608), dtype=dt.int32), dt.float32)
                    huge = reg.vdups(dt.float32(129280.0), dtype=dt.float32)
                    zero = reg.vdups(dt.float32(0.0), dtype=dt.float32)
                    init = reg.vreinterpret(reg.vdups(prefix, dtype=dt.int32), dt.uint32)
                    # Match the original leftmost tie even when every score in
                    # the stripe is -inf, including a completely masked bonus row.
                    lane0 = reg.vcast(reg.varange(dt.int32(glob), dt.int32), dt.float32, mask=fm)
                    best_score, best_tid = neg, lane0
                    raw_score, raw_tid = neg, lane0
                    for k in range(0, 1024, 64):
                        lane = reg.varange(dt.int32(k), dt.int32)
                        good = reg.vlts(lane, dt.int32(count), mask=fm)
                        col = reg.vadds(lane, dt.int32(glob), mask=fm)
                        pf = reg.vcast(
                            reg.vload_unpack(pbuf, k, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=fm
                        )
                        p = reg.vselect(pf, neg, cond_mask=good)
                        logit = p
                        if residual != 0:
                            q = reg.vcast(
                                reg.vload_unpack(qbuf, k, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=fm
                            )
                            px = reg.vexp_sub(p, reg.vdups(lp0, dtype=dt.float32), mask=fm)
                            qx = reg.vexp_sub(q, reg.vdups(lq0, dtype=dt.float32), mask=fm)
                            mass = reg.vsub(px, qx, mask=fm)
                            logit = reg.vselect(
                                reg.vlog(reg.vmax(mass, zero, mask=fm), mask=fm),
                                neg,
                                cond_mask=reg.vgt(mass, zero, mask=fm),
                            )
                        # vLLM murmur3_uniform32, retaining all 32 bits near u=0.
                        key = reg.vmuls(reg.vreinterpret(col, dt.uint32), dt.uint32(0xCC9E2D51), mask=fm)
                        key = reg.vbitwise_or(reg.vshl(key, 15, mask=fm), reg.vshr(key, 17, mask=fm), mask=fm)
                        h = reg.vbitwise_xor(init, reg.vmuls(key, dt.uint32(0x1B873593), mask=fm), mask=fm)
                        h = reg.vbitwise_or(reg.vshl(h, 13, mask=fm), reg.vshr(h, 19, mask=fm), mask=fm)
                        h = reg.vadds(reg.vmuls(h, dt.uint32(5), mask=fm), dt.uint32(0xE6546B64), mask=fm)
                        h = reg.vbitwise_xor(h, reg.vdups(dt.uint32(16), dtype=dt.uint32), mask=fm)
                        h = reg.vbitwise_xor(h, reg.vshr(h, 16, mask=fm), mask=fm)
                        h = reg.vmuls(h, dt.uint32(0x85EBCA6B), mask=fm)
                        h = reg.vbitwise_xor(h, reg.vshr(h, 13, mask=fm), mask=fm)
                        h = reg.vmuls(h, dt.uint32(0xC2B2AE35), mask=fm)
                        h = reg.vbitwise_xor(h, reg.vshr(h, 16, mask=fm), mask=fm)
                        high = reg.vreinterpret(reg.vshr(h, 16, mask=fm), dt.int32)
                        low = reg.vreinterpret(
                            reg.vbitwise_and(h, reg.vdups(dt.uint32(65535), dtype=dt.uint32), mask=fm), dt.int32
                        )
                        hi = reg.vmuls(reg.vcast(high, dt.float32, mask=fm), dt.float32(1.52587890625e-05), mask=fm)
                        lo = reg.vadds(reg.vcast(low, dt.float32, mask=fm), dt.float32(0.5), mask=fm)
                        u = reg.vadd(hi, reg.vmuls(lo, dt.float32(2.3283064365386963e-10), mask=fm), mask=fm)
                        poly = reg.vdups(dt.float32(0.125), dtype=dt.float32)
                        for t in range_constexpr(7):
                            poly = reg.vadds(reg.vmul(poly, u, mask=fm), dt.float32(1.0 / (7 - t)), mask=fm)
                        direct = reg.vsub(reg.vdups(dt.float32(1.0), dtype=dt.float32), u, mask=fm)
                        direct = reg.vsub(
                            zero,
                            reg.vlog(reg.vmaxs(direct, dt.float32(5.960464477539063e-08), mask=fm), mask=fm),
                            mask=fm,
                        )
                        race = reg.vselect(
                            reg.vmul(u, poly, mask=fm), direct, cond_mask=reg.vlts(u, dt.float32(0.25), mask=fm)
                        )
                        score = reg.vselect(reg.vsub(logit, reg.vlog(race, mask=fm), mask=fm), neg, cond_mask=good)
                        tid = reg.vcast(col, dt.float32, mask=fm)
                        gt0 = reg.vgt(score, best_score, mask=fm)
                        best_score = reg.vselect(score, best_score, cond_mask=gt0)
                        best_tid = reg.vselect(tid, best_tid, cond_mask=gt0)
                        gt1 = reg.vgt(p, raw_score, mask=fm)
                        raw_score = reg.vselect(p, raw_score, cond_mask=gt1)
                        raw_tid = reg.vselect(tid, raw_tid, cond_mask=gt1)
                    peak0 = reg.vdup(reg.vreduce_max(best_score, mask=fm), mask=fm)
                    ids0 = reg.vselect(best_tid, huge, cond_mask=reg.veq(best_score, peak0, mask=fm))
                    reg.vstore_first(stat, 0, peak0)
                    reg.vstore_first(stat, 1, reg.vreduce_min(ids0, mask=fm))
                    peak1 = reg.vdup(reg.vreduce_max(raw_score, mask=fm), mask=fm)
                    ids1 = reg.vselect(raw_tid, huge, cond_mask=reg.veq(raw_score, peak1, mask=fm))
                    reg.vstore_first(stat, 2, peak1)
                    reg.vstore_first(stat, 3, reg.vreduce_min(ids1, mask=fm))
                vec_pipe_barrier(PIPE.ALL)
                win_tx = Buffer(MemLoc.UB, dt.uint16, make_layout((128,)))
                _packet(stat, win_tx, generation)
                encoded_winners = from_tensor(win_tx, dt.uint32, make_layout((64,)))
                dest = from_tensor(window, dt.uint32, make_layout((8,)), offset=second_area + b * 32)
                mem_copy(dest, encoded_winners[:8], options=copy_options(l2_cache_ctl=4))
                vec_pipe_barrier(PIPE.ALL)
                scalar.data_barrier(scope="gm")
            if d.const_expr(stage):
                global_sync_all()
            if b == 0:
                wire = Buffer(MemLoc.UB, dt.uint32, make_layout((1024,)))
                packet = from_tensor(wire, dt.uint16, make_layout((2048,)))
                payload = from_tensor(stat, dt.uint16, make_layout((1024,)))
                status = Buffer(MemLoc.UB, dt.uint16, make_layout((16,)))
                bad = dt.int32(1)
                # Consume only the exact UB snapshot whose tags we checked.
                # The final DONE still protects it from a fast writer.
                while bad != 0:
                    _scalar_to_dma()
                    for j in range_constexpr(8):
                        src = _gm_view(dt.int64(peers[j]) + second_area, 128, dt.uint32)
                        mem_copy(wire[j * 128 : j * 128 + 128], src, options=copy_options(l2_cache_ctl=4))
                    vec_pipe_barrier(PIPE.ALL)
                    with vf(mode="simd"):
                        mask = reg.full_mask(elem_bits=16)
                        match = reg.vdups(dt.uint16(generation), dtype=dt.uint16)
                        err = reg.vdups(dt.uint16(0), dtype=dt.uint16)
                        for j in range_constexpr(8):
                            lo, hi = reg.vdeinterleave(reg.vload(packet, j * 256), reg.vload(packet, j * 256 + 128))
                            err = reg.vbitwise_or(err, reg.vbitwise_xor(hi, match, mask=mask), mask=mask)
                            reg.vstore(payload, j * 128, lo, mask)
                        reg.vstore_first(status, 0, reg.vreduce_max(err, mask=mask))
                    vec_pipe_barrier(PIPE.ALL)
                    scalar.data_barrier(scope="ub")
                    bad = dt.int32(status[0])
                # Compare the two halves lane-wise and resolve true ties by ID.
                with vf(mode="simd"):
                    fm = reg.full_mask()
                    lane = reg.varange(dt.int32(0), dt.int32)
                    key = reg.vmuls(lane, dt.int32(4), mask=fm)
                    ix = reg.vreinterpret(key, dt.uint32)
                    huge = reg.vdups(dt.float32(129280.0), dtype=dt.float32)
                    for j in range_constexpr(2):
                        a = reg.vgather(stat, reg.vadds(ix, dt.uint32(j * 2), mask=fm), mask=fm)
                        c = reg.vgather(stat, reg.vadds(ix, dt.uint32(j * 2 + 256), mask=fm), mask=fm)
                        ai = reg.vgather(stat, reg.vadds(ix, dt.uint32(j * 2 + 1), mask=fm), mask=fm)
                        ci = reg.vgather(stat, reg.vadds(ix, dt.uint32(j * 2 + 257), mask=fm), mask=fm)
                        best = reg.vdup(reg.vreduce_max(reg.vmax(a, c, mask=fm), mask=fm), mask=fm)
                        topa = reg.vselect(ai, huge, cond_mask=reg.veq(best, a, mask=fm))
                        topc = reg.vselect(ci, huge, cond_mask=reg.veq(best, c, mask=fm))
                        win = reg.vreduce_min(reg.vmin(topa, topc, mask=fm), mask=fm)
                        reg.vstore_first(top, j * 2, best)
                        reg.vstore_first(top, j * 2 + 1, win)
                vec_pipe_barrier(PIPE.ALL)
                bits = from_tensor(top, dt.int32, make_layout((256,)))
                token = dt.int64(top[1]) if bits[0] != -8388608 else dt.int64(top[3])
                for i in range_constexpr(m - 1):
                    if i < first:
                        scalar.vec_store_bypass(out.ptr(i), dt.int64(summary[i * 8 + 5]))
                scalar.vec_store_bypass(out.ptr(first), token)
                scalar.vec_store_bypass(sizes.ptr(0), dt.int32(first + 1) if partial == 0 else dt.int32(0))
                scalar.vec_store_bypass(sizes.ptr(1), dt.int32(m - 1 - first) if partial == 0 else dt.int32(0))
                if d.const_expr(stage):
                    _stage_bonus(partial, first, req, token, qids, last, total, history, bins, next_prefill, hist, bin_width)
                scalar.vec_store_bypass(counter, epoch + dt.uint64(1))
                scalar.data_barrier(scope="gm")

    _body = _tagged_body if tagged else _ring_body
    if stage:

        @kernel(schedmode=1)
        def _resolve(
            x: Tensor,
            cache: dt.uint64,
            s0: dt.int64,
            s1: dt.int64,
            scratch: Tensor,
            out: Tensor,
            sizes: Tensor,
            window: Tensor,
            rank_id: dt.uint64,
            idx: Tensor,
            ids: Tensor,
            order: Tensor,
            pos: Tensor,
            loc: Tensor,
            prefill: Tensor,
            seq: Tensor,
            seeds: Tensor,
            table: Tensor,
            cu: Tensor,
            counts: Tensor,
            computed: dt.uint64,
            last: dt.uint64,
            bins: dt.uint64,
            history: dt.uint64,
            total: dt.uint64,
            next_prefill: dt.uint64,
            temp: dt.uint64,
            blocks: dt.uint64,
            aux0: dt.uint64,
            aux1: dt.uint64,
            aux2: dt.uint64,
            qids: dt.uint64,
            qpos: dt.uint64,
            qstart: dt.uint64,
            qlens: dt.uint64,
            qslots: dt.uint64,
            qpad: dt.uint64,
            cpos: dt.uint64,
            cslots: dt.uint64,
            sidx: dt.uint64,
            spos: dt.uint64,
            sreq: dt.uint64,
            otemp: dt.uint64,
            oseeds: dt.uint64,
            staging: dt.uint64,
            mask_id: dt.int64,
            page_size: dt.int64,
            stride: dt.int64,
            pages: dt.int64,
            max_len: dt.int64,
            hist: dt.int64,
            bin_width: dt.int64,
        ):
            _body(
                x,
                cache,
                s0,
                s1,
                scratch,
                out,
                sizes,
                window,
                rank_id,
                idx,
                ids,
                order,
                pos,
                loc,
                prefill,
                seq,
                seeds,
                table,
                cu,
                counts,
                computed,
                last,
                bins,
                history,
                total,
                next_prefill,
                temp,
                blocks,
                aux0,
                aux1,
                aux2,
                qids,
                qpos,
                qstart,
                qlens,
                qslots,
                qpad,
                cpos,
                cslots,
                sidx,
                spos,
                sreq,
                otemp,
                oseeds,
                staging,
                mask_id,
                page_size,
                stride,
                pages,
                max_len,
                hist,
                bin_width,
            )

        @host
        def run(
            x: Tensor,
            cache: dt.uint64,
            s0: dt.int64,
            s1: dt.int64,
            scratch: Tensor,
            out: Tensor,
            sizes: Tensor,
            window: Tensor,
            rank: dt.uint64,
            idx: Tensor,
            ids: Tensor,
            order: Tensor,
            pos: Tensor,
            loc: Tensor,
            prefill: Tensor,
            seq: Tensor,
            seeds: Tensor,
            table: Tensor,
            cu: Tensor,
            counts: Tensor,
            computed: dt.uint64,
            last: dt.uint64,
            bins: dt.uint64,
            history: dt.uint64,
            total: dt.uint64,
            next_prefill: dt.uint64,
            temp: dt.uint64,
            blocks: dt.uint64,
            aux0: dt.uint64,
            aux1: dt.uint64,
            aux2: dt.uint64,
            qids: dt.uint64,
            qpos: dt.uint64,
            qstart: dt.uint64,
            qlens: dt.uint64,
            qslots: dt.uint64,
            qpad: dt.uint64,
            cpos: dt.uint64,
            cslots: dt.uint64,
            sidx: dt.uint64,
            spos: dt.uint64,
            sreq: dt.uint64,
            otemp: dt.uint64,
            oseeds: dt.uint64,
            staging: dt.uint64,
            mask_id: dt.int64,
            page_size: dt.int64,
            stride: dt.int64,
            pages: dt.int64,
            max_len: dt.int64,
            hist: dt.int64,
            bin_width: dt.int64,
        ):
            _resolve[workers](
                x,
                cache,
                s0,
                s1,
                scratch,
                out,
                sizes,
                window,
                rank,
                idx,
                ids,
                order,
                pos,
                loc,
                prefill,
                seq,
                seeds,
                table,
                cu,
                counts,
                computed,
                last,
                bins,
                history,
                total,
                next_prefill,
                temp,
                blocks,
                aux0,
                aux1,
                aux2,
                qids,
                qpos,
                qstart,
                qlens,
                qslots,
                qpad,
                cpos,
                cslots,
                sidx,
                spos,
                sreq,
                otemp,
                oseeds,
                staging,
                mask_id,
                page_size,
                stride,
                pages,
                max_len,
                hist,
                bin_width,
            )

        return d.compile(
            run,
            d.TensorSpec((m, 16160), dt.bfloat16),
            dt.uint64,
            dt.int64,
            dt.int64,
            d.TensorSpec((72,), dt.int32),
            d.TensorSpec((m,), dt.int64),
            d.TensorSpec((2,), dt.int32),
            d.TensorSpec((WINDOW_BYTES,), dt.uint8),
            dt.uint64,
            d.TensorSpec((1,), dt.int64 if idx_int64 else dt.int32),
            d.TensorSpec((Dim("IDS"),), dt.int32),
            d.TensorSpec((m,), dt.int64),
            d.TensorSpec((Dim("POS"),), dt.int64),
            d.TensorSpec((m,), dt.int32),
            d.TensorSpec((Dim("REQ"),), dt.int32),
            d.TensorSpec((1,), dt.int32),
            d.TensorSpec((Dim("SEED"),), dt.int64),
            d.TensorSpec((Dim("TABLE"), m - 1), dt.int64),
            d.TensorSpec((2,), dt.int32),
            d.TensorSpec((2,), dt.int64),
            *([dt.uint64] * 25),
            *([dt.int64] * 7),
        )

    else:

        @kernel(schedmode=1)
        def _resolve(
            x: Tensor,
            cache: dt.uint64,
            s0: dt.int64,
            s1: dt.int64,
            scratch: Tensor,
            out: Tensor,
            sizes: Tensor,
            window: Tensor,
            rank_id: dt.uint64,
            idx: Tensor,
            ids: Tensor,
            order: Tensor,
            pos: Tensor,
            loc: Tensor,
            prefill: Tensor,
            seq: Tensor,
            seeds: Tensor,
            table: Tensor,
            cu: Tensor,
            counts: Tensor,
        ):
            _body(
                x,
                cache,
                s0,
                s1,
                scratch,
                out,
                sizes,
                window,
                rank_id,
                idx,
                ids,
                order,
                pos,
                loc,
                prefill,
                seq,
                seeds,
                table,
                cu,
                counts,
                dt.uint64(0),
                dt.uint64(0),
                dt.uint64(0),
                dt.uint64(0),
                dt.uint64(0),
                dt.uint64(0),
                dt.uint64(0),
                dt.uint64(0),
                dt.uint64(0),
                dt.uint64(0),
                dt.uint64(0),
                dt.uint64(0),
                dt.uint64(0),
                dt.uint64(0),
                dt.uint64(0),
                dt.uint64(0),
                dt.uint64(0),
                dt.uint64(0),
                dt.uint64(0),
                dt.uint64(0),
                dt.uint64(0),
                dt.uint64(0),
                dt.uint64(0),
                dt.uint64(0),
                dt.uint64(0),
            )

        @host
        def run(
            x: Tensor,
            cache: dt.uint64,
            s0: dt.int64,
            s1: dt.int64,
            scratch: Tensor,
            out: Tensor,
            sizes: Tensor,
            window: Tensor,
            rank: dt.uint64,
            idx: Tensor,
            ids: Tensor,
            order: Tensor,
            pos: Tensor,
            loc: Tensor,
            prefill: Tensor,
            seq: Tensor,
            seeds: Tensor,
            table: Tensor,
            cu: Tensor,
            counts: Tensor,
        ):
            _resolve[workers](
                x,
                cache,
                s0,
                s1,
                scratch,
                out,
                sizes,
                window,
                rank,
                idx,
                ids,
                order,
                pos,
                loc,
                prefill,
                seq,
                seeds,
                table,
                cu,
                counts,
            )

        return d.compile(
            run,
            d.TensorSpec((m, 16160), dt.bfloat16),
            dt.uint64,
            dt.int64,
            dt.int64,
            d.TensorSpec((72,), dt.int32),
            d.TensorSpec((m,), dt.int64),
            d.TensorSpec((2,), dt.int32),
            d.TensorSpec((WINDOW_BYTES,), dt.uint8),
            dt.uint64,
            d.TensorSpec((1,), dt.int64 if idx_int64 else dt.int32),
            d.TensorSpec((Dim("IDS"),), dt.int32),
            d.TensorSpec((m,), dt.int64),
            d.TensorSpec((Dim("POS"),), dt.int64),
            d.TensorSpec((m,), dt.int32),
            d.TensorSpec((Dim("REQ"),), dt.int32),
            d.TensorSpec((1,), dt.int32),
            d.TensorSpec((Dim("SEED"),), dt.int64),
            d.TensorSpec((Dim("TABLE"), m - 1), dt.int64),
            d.TensorSpec((2,), dt.int32),
            d.TensorSpec((2,), dt.int64),
        )


@device_program
def compile_resolve(m: int, pause: int) -> Callable[..., Any]:
    """Compile the uncounted or variable-length TP8 verifier for six or seven rows."""
    if m == 6 and pause == 8:
        from .._internal import ascendc

        aot = ascendc.program("verify_resolve_t6")
        if aot is not None:
            return aot
    import cannbotdsl as d
    from cannbotdsl import (
        PIPE,
        Buffer,
        MemLoc,
        Tensor,
        copy_options,
        get_block_idx,
        host,
        kernel,
        mem_copy,
        scalar,
    )
    from cannbotdsl import (
        dtypes as dt,
    )
    from cannbotdsl.lang.constexpr import range_constexpr
    from cannbotdsl.lang.vf import vf
    from cannbotdsl.ops import reg
    from cannbotdsl.ops.sync import global_sync_all, vec_pipe_barrier
    from cannbotdsl.tensor import from_tensor, make_layout

    from ..comm.config import (
        ARRIVE_OFFSET,
        DATA_OFFSET,
        DONE_OFFSET,
        FLAG_ROW_BYTES,
        SLOT_BYTES,
        WINDOW_BYTES,
        slot_index,
    )
    from ..comm.ubmem_dsl import _counter, _gm_view, _peer_table, _poll_peers, _publish, _scalar_to_dma

    @kernel(schedmode=1)
    def _resolve(
        x: Tensor,
        cache: dt.uint64,
        s0: dt.int64,
        s1: dt.int64,
        scratch: Tensor,
        out: Tensor,
        sizes: Tensor,
        window: Tensor,
        rank_id: dt.uint64,
    ):
        b = dt.int64(get_block_idx())
        rank = dt.int64(rank_id)
        epoch = scalar.load_bypass(_counter(window).ptr(0))
        slot = slot_index(dt.int64(epoch))
        nxt = slot_index(slot + 1)
        first_area = DATA_OFFSET + slot * SLOT_BYTES
        second_area = DATA_OFFSET + nxt * SLOT_BYTES
        peers = Buffer(MemLoc.UB, dt.uint64, make_layout((8,)))
        mem_copy(from_tensor(peers, dt.uint32, make_layout((16,))), _peer_table(window))
        stat = Buffer(MemLoc.UB, dt.float32, make_layout((512,)))
        as_int = from_tensor(stat, dt.int32, make_layout((512,)))
        summary = Buffer(MemLoc.UB, dt.int32, make_layout((64,)))
        each = from_tensor(summary, dt.float32, make_layout((64,)))
        req = scalar.load_bypass(scratch.ptr(64))
        partial = scalar.load_bypass(scratch.ptr(65))
        vec_pipe_barrier(PIPE.ALL)
        if b == 0:
            arr = ARRIVE_OFFSET + slot * FLAG_ROW_BYTES
            _publish(peers, rank, arr, epoch)
            _poll_peers(window, rank, arr, nxt, epoch, pause)
        global_sync_all()
        # The six (or seven) row owners read all 64 tiles of one row.
        # The last four words come from rank zero, including the random prefix.
        if b < m:
            _scalar_to_dma()
            for j in range_constexpr(8):
                source = _gm_view(dt.int64(peers[j]) + first_area + b * 256, 64, dt.float32)
                mem_copy(stat[j * 64 : j * 64 + 64], source, options=copy_options(l2_cache_ctl=4))
            vec_pipe_barrier(PIPE.ALL)
            with vf(mode="simd"):
                fm = reg.full_mask()
                col = reg.varange(dt.int32(0), dt.int32)
                off = reg.vadd(col, reg.vmuls(reg.vshr(col, 3, mask=fm), dt.int32(56), mask=fm), mask=fm)
                base = reg.vreinterpret(off, dt.uint32)
                zero = reg.vdups(dt.float32(0.0), dtype=dt.float32)
                nil = reg.vdups(dt.int32(0), dtype=dt.int32)
                neginf = reg.vreinterpret(reg.vdups(dt.int32(-8388608), dtype=dt.int32), dt.float32)
                pm = reg.vgather(stat, reg.vadds(base, dt.uint32(0), mask=fm), mask=fm)
                ps = reg.vgather(stat, reg.vadds(base, dt.uint32(8), mask=fm), mask=fm)
                px = reg.vgather(stat, reg.vadds(base, dt.uint32(16), mask=fm), mask=fm)
                mp = reg.vdup(reg.vreduce_max(pm, mask=fm), mask=fm)
                mp = reg.vselect(mp, zero, cond_mask=reg.vgt(mp, neginf, mask=fm))
                total_p = reg.vreduce_sum(reg.vmul(ps, reg.vexp_sub(pm, mp, mask=fm), mask=fm), mask=fm)
                lp = reg.vadd(mp, reg.vlog(reg.vdup(total_p, mask=fm), mask=fm), mask=fm)
                vp = reg.vsub(reg.vdup(reg.vreduce_sum(px, mask=fm), mask=fm), lp, mask=fm)
                qm = reg.vgather(stat, reg.vadds(base, dt.uint32(24), mask=fm), mask=fm)
                qs = reg.vgather(stat, reg.vadds(base, dt.uint32(32), mask=fm), mask=fm)
                qx = reg.vgather(stat, reg.vadds(base, dt.uint32(40), mask=fm), mask=fm)
                mq = reg.vdup(reg.vreduce_max(qm, mask=fm), mask=fm)
                mq = reg.vselect(mq, zero, cond_mask=reg.vgt(mq, neginf, mask=fm))
                total_q = reg.vreduce_sum(reg.vmul(qs, reg.vexp_sub(qm, mq, mask=fm), mask=fm), mask=fm)
                lq = reg.vadd(mq, reg.vlog(reg.vdup(total_q, mask=fm), mask=fm), mask=fm)
                vq = reg.vsub(reg.vdup(reg.vreduce_sum(qx, mask=fm), mask=fm), lq, mask=fm)
                valid = reg.vload_broadcast(as_int, 50)
                ratio = reg.vadd(reg.vload_broadcast(stat, 48), vq, mask=fm)
                take = reg.vselect(valid, nil, cond_mask=reg.vgt(vp, ratio, mask=fm))
                reg.vstore_first(summary, 0, take)
                reg.vstore_first(each, 1, lp)
                reg.vstore_first(each, 2, lq)
                reg.vstore_first(summary, 3, valid)
                reg.vstore_first(summary, 4, reg.vload_broadcast(as_int, 49))
                reg.vstore_first(summary, 5, reg.vload_broadcast(as_int, 51))
            vec_pipe_barrier(PIPE.ALL)
            mem_copy(scratch[b * 8 : b * 8 + 8], summary[:8], options=copy_options(l2_cache_ctl=1))
            vec_pipe_barrier(PIPE.ALL)
        global_sync_all()
        if b == 0:
            _publish(peers, rank, DONE_OFFSET + slot * FLAG_ROW_BYTES, epoch)
        _scalar_to_dma()
        mem_copy(summary, scratch[:64], options=copy_options(l2_cache_ctl=2))
        vec_pipe_barrier(PIPE.ALL)
        first = dt.int64(m - 1)
        for i in range_constexpr(m - 1):
            if summary[(m - 2 - i) * 8] == 0:
                first = dt.int64(m - 2 - i)
        lp0 = each[first * 8 + 1]
        lq0 = each[first * 8 + 2]
        residual = summary[first * 8 + 3]
        prefix = summary[first * 8 + 4]
        # Exactly one 1024-token stripe per AIV. Last stripe has 800 tokens.
        pbuf = Buffer(MemLoc.UB, dt.bfloat16, make_layout((1024,)))
        qbuf = Buffer(MemLoc.UB, dt.bfloat16, make_layout((1024,)))
        top = Buffer(MemLoc.UB, dt.float32, make_layout((256,)))
        start = b * 1024
        glob = start + rank * 16160
        count = dt.int64(1024) if b < 15 else dt.int64(800)
        _scalar_to_dma()
        row = from_tensor(x, dt.bfloat16, make_layout((16160,)), offset=first * 32320)
        mem_copy(pbuf[:count], row[start : start + count])
        if residual != 0:
            ptr = dt.int64(cache) + dt.int64(req) * s0 + first * s1 + glob * 2
            mem_copy(qbuf[:count], _gm_view(ptr, 1024, dt.bfloat16)[:count])
        vec_pipe_barrier(PIPE.ALL)
        with vf(mode="simd"):
            fm = reg.full_mask()
            neg = reg.vreinterpret(reg.vdups(dt.int32(-8388608), dtype=dt.int32), dt.float32)
            huge = reg.vdups(dt.float32(129280.0), dtype=dt.float32)
            zero = reg.vdups(dt.float32(0.0), dtype=dt.float32)
            init = reg.vreinterpret(reg.vdups(prefix, dtype=dt.int32), dt.uint32)
            # Match the original leftmost tie even when every score in
            # the stripe is -inf, including a completely masked bonus row.
            lane0 = reg.vcast(reg.varange(dt.int32(glob), dt.int32), dt.float32, mask=fm)
            reg.vstore(top, 0, neg, fm)
            reg.vstore(top, 64, lane0, fm)
            reg.vstore(top, 128, neg, fm)
            reg.vstore(top, 192, lane0, fm)
            reg.vmem_bar(mode="vst_vld")
            for k in range(0, 1024, 64):
                lane = reg.varange(dt.int32(k), dt.int32)
                good = reg.vlts(lane, dt.int32(count), mask=fm)
                col = reg.vadds(lane, dt.int32(glob), mask=fm)
                pf = reg.vcast(reg.vload_unpack(pbuf, k, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=fm)
                p = reg.vselect(pf, neg, cond_mask=good)
                logit = p
                if residual != 0:
                    q = reg.vcast(reg.vload_unpack(qbuf, k, unpack_mode=reg.UnpackMode.B16_TO_B32), dt.float32, mask=fm)
                    px = reg.vexp_sub(p, reg.vdups(lp0, dtype=dt.float32), mask=fm)
                    qx = reg.vexp_sub(q, reg.vdups(lq0, dtype=dt.float32), mask=fm)
                    mass = reg.vsub(px, qx, mask=fm)
                    logit = reg.vselect(
                        reg.vlog(reg.vmax(mass, zero, mask=fm), mask=fm), neg, cond_mask=reg.vgt(mass, zero, mask=fm)
                    )
                # vLLM murmur3_uniform32, retaining all 32 bits near u=0.
                key = reg.vmuls(reg.vreinterpret(col, dt.uint32), dt.uint32(0xCC9E2D51), mask=fm)
                key = reg.vbitwise_or(reg.vshl(key, 15, mask=fm), reg.vshr(key, 17, mask=fm), mask=fm)
                h = reg.vbitwise_xor(init, reg.vmuls(key, dt.uint32(0x1B873593), mask=fm), mask=fm)
                h = reg.vbitwise_or(reg.vshl(h, 13, mask=fm), reg.vshr(h, 19, mask=fm), mask=fm)
                h = reg.vadds(reg.vmuls(h, dt.uint32(5), mask=fm), dt.uint32(0xE6546B64), mask=fm)
                h = reg.vbitwise_xor(h, reg.vdups(dt.uint32(16), dtype=dt.uint32), mask=fm)
                h = reg.vbitwise_xor(h, reg.vshr(h, 16, mask=fm), mask=fm)
                h = reg.vmuls(h, dt.uint32(0x85EBCA6B), mask=fm)
                h = reg.vbitwise_xor(h, reg.vshr(h, 13, mask=fm), mask=fm)
                h = reg.vmuls(h, dt.uint32(0xC2B2AE35), mask=fm)
                h = reg.vbitwise_xor(h, reg.vshr(h, 16, mask=fm), mask=fm)
                high = reg.vreinterpret(reg.vshr(h, 16, mask=fm), dt.int32)
                low = reg.vreinterpret(
                    reg.vbitwise_and(h, reg.vdups(dt.uint32(65535), dtype=dt.uint32), mask=fm), dt.int32
                )
                hi = reg.vmuls(reg.vcast(high, dt.float32, mask=fm), dt.float32(1.52587890625e-05), mask=fm)
                lo = reg.vadds(reg.vcast(low, dt.float32, mask=fm), dt.float32(0.5), mask=fm)
                u = reg.vadd(hi, reg.vmuls(lo, dt.float32(2.3283064365386963e-10), mask=fm), mask=fm)
                poly = reg.vdups(dt.float32(0.125), dtype=dt.float32)
                for t in range_constexpr(7):
                    poly = reg.vadds(reg.vmul(poly, u, mask=fm), dt.float32(1.0 / (7 - t)), mask=fm)
                direct = reg.vsub(reg.vdups(dt.float32(1.0), dtype=dt.float32), u, mask=fm)
                direct = reg.vsub(
                    zero, reg.vlog(reg.vmaxs(direct, dt.float32(5.960464477539063e-08), mask=fm), mask=fm), mask=fm
                )
                race = reg.vselect(reg.vmul(u, poly, mask=fm), direct, cond_mask=reg.vlts(u, dt.float32(0.25), mask=fm))
                score = reg.vselect(reg.vsub(logit, reg.vlog(race, mask=fm), mask=fm), neg, cond_mask=good)
                tid = reg.vcast(col, dt.float32, mask=fm)
                old0 = reg.vload(top, 0)
                gt0 = reg.vgt(score, old0, mask=fm)
                reg.vstore(top, 0, reg.vselect(score, old0, cond_mask=gt0), fm)
                reg.vstore(top, 64, reg.vselect(tid, reg.vload(top, 64), cond_mask=gt0), fm)
                old1 = reg.vload(top, 128)
                gt1 = reg.vgt(p, old1, mask=fm)
                reg.vstore(top, 128, reg.vselect(p, old1, cond_mask=gt1), fm)
                reg.vstore(top, 192, reg.vselect(tid, reg.vload(top, 192), cond_mask=gt1), fm)
                reg.vmem_bar(mode="vst_vld")
            for j in range_constexpr(2):
                vals = reg.vload(top, j * 128)
                peak = reg.vdup(reg.vreduce_max(vals, mask=fm), mask=fm)
                ids = reg.vselect(reg.vload(top, j * 128 + 64), huge, cond_mask=reg.veq(vals, peak, mask=fm))
                reg.vstore_first(stat, 2 * j, peak)
                reg.vstore_first(stat, 2 * j + 1, reg.vreduce_min(ids, mask=fm))
        vec_pipe_barrier(PIPE.ALL)
        pairs = from_tensor(window, dt.int32, make_layout((64,)), offset=second_area)
        for j in range_constexpr(4):
            scalar.vec_store_bypass(pairs.ptr(j * 16 + b), as_int[j])
        scalar.data_barrier(scope="gm")
        global_sync_all()
        if b == 0:
            second = epoch + dt.uint64(1)
            arr2 = ARRIVE_OFFSET + nxt * FLAG_ROW_BYTES
            _publish(peers, rank, arr2, second)
            _poll_peers(window, rank, arr2, slot_index(nxt + 1), second, pause)
            _scalar_to_dma()
            for j in range_constexpr(8):
                src = _gm_view(dt.int64(peers[j]) + second_area, 64, dt.float32)
                mem_copy(stat[j * 64 : j * 64 + 64], src, options=copy_options(l2_cache_ctl=4))
            vec_pipe_barrier(PIPE.ALL)
            # Compare the two halves lane-wise and resolve true ties by ID.
            with vf(mode="simd"):
                fm = reg.full_mask()
                lane = reg.varange(dt.int32(0), dt.int32)
                key = reg.vadd(lane, reg.vmuls(reg.vshr(lane, 4, mask=fm), dt.int32(48), mask=fm), mask=fm)
                ix = reg.vreinterpret(key, dt.uint32)
                huge = reg.vdups(dt.float32(129280.0), dtype=dt.float32)
                for j in range_constexpr(2):
                    a = reg.vgather(stat, reg.vadds(ix, dt.uint32(j * 32), mask=fm), mask=fm)
                    c = reg.vgather(stat, reg.vadds(ix, dt.uint32(j * 32 + 256), mask=fm), mask=fm)
                    ai = reg.vgather(stat, reg.vadds(ix, dt.uint32(j * 32 + 16), mask=fm), mask=fm)
                    ci = reg.vgather(stat, reg.vadds(ix, dt.uint32(j * 32 + 272), mask=fm), mask=fm)
                    best = reg.vdup(reg.vreduce_max(reg.vmax(a, c, mask=fm), mask=fm), mask=fm)
                    topa = reg.vselect(ai, huge, cond_mask=reg.veq(best, a, mask=fm))
                    topc = reg.vselect(ci, huge, cond_mask=reg.veq(best, c, mask=fm))
                    win = reg.vreduce_min(reg.vmin(topa, topc, mask=fm), mask=fm)
                    reg.vstore_first(top, j * 2, best)
                    reg.vstore_first(top, j * 2 + 1, win)
            vec_pipe_barrier(PIPE.ALL)
            bits = from_tensor(top, dt.int32, make_layout((256,)))
            token = dt.int64(top[1]) if bits[0] != -8388608 else dt.int64(top[3])
            for i in range_constexpr(m - 1):
                if i < first:
                    scalar.vec_store_bypass(out.ptr(i), dt.int64(summary[i * 8 + 5]))
            scalar.vec_store_bypass(out.ptr(first), token)
            scalar.vec_store_bypass(sizes.ptr(0), dt.int32(first + 1) if partial == 0 else dt.int32(0))
            scalar.vec_store_bypass(sizes.ptr(1), dt.int32(m - 1 - first) if partial == 0 else dt.int32(0))
            _publish(peers, rank, DONE_OFFSET + nxt * FLAG_ROW_BYTES, second)
            scalar.vec_store_bypass(_counter(window).ptr(0), second + dt.uint64(1))
            scalar.data_barrier(scope="gm")

    @host
    def run(
        x: Tensor,
        cache: dt.uint64,
        s0: dt.int64,
        s1: dt.int64,
        scratch: Tensor,
        out: Tensor,
        sizes: Tensor,
        window: Tensor,
        rank: dt.uint64,
    ):
        _resolve[16](x, cache, s0, s1, scratch, out, sizes, window, rank)

    return d.compile(
        run,
        d.TensorSpec((m, 16160), dt.bfloat16),
        dt.uint64,
        dt.int64,
        dt.int64,
        d.TensorSpec((72,), dt.int32),
        d.TensorSpec((m,), dt.int64),
        d.TensorSpec((2,), dt.int32),
        d.TensorSpec((WINDOW_BYTES,), dt.uint8),
        dt.uint64,
    )
