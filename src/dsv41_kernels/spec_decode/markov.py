# SPDX-License-Identifier: Apache-2.0
"""TP8 DSpark on Ascend950. One 16,160-row shard per rank, one MIX launch."""

import torch
import triton
import triton.language as tl

from .._internal.checks import check_device, check_tensor
from .._internal.core_grid import CoreGrid, stream_grid
from .._internal.programs import device_program
from .._internal.sampling import _log1p_neg_stable, murmur3_uniform32, spec_step_seed
from .._internal.sync_contract import MARKOV_EMB_READY, MARKOV_NEXT_SYNC, MARKOV_REDUCE_SYNC
from ..comm import UbMemWindowContext

C = 16160
V = 129280
R = 256
S = 5


@triton.jit
def _prepare(
    idx,
    positions,
    prev,
    temperatures,
    seeds,
    rows,
    meta,
    noise,
    rank,
    NREQ: tl.constexpr,
    NROW: tl.constexpr,
    MAPPED: tl.constexpr,
    HAS_TEMP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    block = tl.program_id(0)
    req = tl.load(idx).to(tl.int32)
    valid = (req >= 0) & (req < NREQ)
    temp = tl.load(temperatures + req, mask=valid, other=0.0).to(tl.float32) if HAS_TEMP else 0.0
    if block == 0:
        tok = tl.load(prev, mask=valid, other=0).to(tl.int32)
        row = tl.load(rows + req, mask=valid, other=-1).to(tl.int32) if MAPPED else req
        row = tl.where(valid & (row >= 0) & (row < NROW), row, -1)
        tl.store(meta, tl.where((tok >= 0) & (tok < 129280), tok, 0))
        tl.store(meta + 1, row)
        tl.store(
            meta + 2, tl.full((), 0.0, tl.float32).to(tl.int32) if not HAS_TEMP else temp.to(tl.int32, bitcast=True)
        )
    if HAS_TEMP:
        if temp > 0.0:
            step = block // (16384 // BLOCK)
            col = (block % (16384 // BLOCK)) * BLOCK + tl.arange(0, BLOCK)
            seed = spec_step_seed(tl.load(seeds + req), step)
            pos = tl.load(positions + step).to(tl.int64) - 1 + (1 << 30)
            # vLLM drafting stream. Never renumber keys within a shard.
            u = murmur3_uniform32(seed, pos, rank * 16160 + col)
            tl.store(noise + step * 16160 + col, -tl.log(-_log1p_neg_stable(u)), mask=col < 16160)


@triton.jit
def _opt65_swa_plan5(
    slots,
    cu,
    pos,
    seq,
    coords,
    flat,
    idx,
    lengths,
    c0,
    s0,
    c1,
    s1,
    oc0,
    os0,
    oc1,
    os1,
    plan,
    table,
    PAGE: tl.constexpr,
    N: tl.constexpr,
    idx_map,
    sample_pos,
    prev,
    temperatures,
    seeds,
    meta,
    noise,
    rank,
    NREQ: tl.constexpr,
    NROW: tl.constexpr,
    PREP: tl.constexpr,
):
    pid = tl.program_id(0)
    if PREP:
        if pid < 40:
            _prepare(
                idx_map,
                sample_pos,
                prev,
                temperatures,
                seeds,
                idx_map,
                meta,
                noise,
                rank,
                NREQ,
                NROW,
                False,
                True,
                2048,
            )
            return
        pid -= 40
    if pid == 11:
        row = tl.minimum(5, tl.maximum(0, tl.load(cu + 1)))
        off = tl.arange(0, 1024)
        tl.store(plan + off, tl.load(table + row * 1024 + off))
    elif pid == 0:
        tok = tl.arange(0, 8)
        slot = tl.load(slots + tok, tok < 5, other=-1).to(tl.int64)
        end = tl.load(cu + 1)
        valid = (tok < end) & (slot >= 0)
        physical = tl.maximum(slot, 0)
        tl.store(flat + tok, tl.where(valid, slot, -1), tok < 5)
        tl.store(coords + tok * 2, tl.where(valid, physical // PAGE, -1), tok < 5)
        tl.store(coords + tok * 2 + 1, tl.where(valid, physical % PAGE, -1), tok < 5)
    elif pid <= 5:
        row = pid - 1
        p = tl.load(pos + row)
        off = tl.arange(0, 64)
        src = tl.where((p >= 0) & (p < N), p, 0).to(tl.int32) * 64 + off
        dst = row * 64 + off
        tl.store(oc0 + dst, tl.load(c0 + src))
        tl.store(os0 + dst, tl.load(s0 + src))
        tl.store(oc1 + dst, tl.load(c1 + src))
        tl.store(os1 + dst, tl.load(s1 + src))
    else:
        # One request, five query rows. Preserve the invalid suffix even if
        # the previous graph replay wrote a longer window into this buffer.
        row = pid - 6
        end = tl.load(cu + 1)
        query_len = end - tl.load(cu)
        seq_len = tl.load(seq)
        start = tl.maximum(seq_len - query_len - 128, 0)
        count = tl.where(row < end, seq_len - start, 0)
        col = tl.arange(0, 256)
        tl.store(idx + row * 256 + col, tl.where(col < count, start + col, -1))
        tl.store(lengths + row, count)


@device_program
def _compile(local: bool, sharded: bool, wide: bool, pause: int, grid: CoreGrid):
    if pause == 8 and local != sharded:
        from .._internal import ascendc

        tag = f"markov_{'local' if local else 'sharded'}_{'i64' if wide else 'i32'}"
        aot = ascendc.program(tag, grid)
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
        get_ctrl,
        get_subblock_id,
        host,
        is_aic,
        is_aiv,
        kernel,
        mem_copy,
        scalar,
        set_ctrl,
    )
    from cannbotdsl import (
        dtypes as dt,
    )
    from cannbotdsl.lang.constexpr import range_constexpr
    from cannbotdsl.lang.vf import vf
    from cannbotdsl.ops import reg
    from cannbotdsl.ops.arch import get_system_cycle
    from cannbotdsl.ops.cube import set_mmad_direction
    from cannbotdsl.ops.matmul import matmul
    from cannbotdsl.ops.reg.cast import RoundingMode
    from cannbotdsl.ops.sync import BlockSync, cube_pipe_barrier, vec_pipe_barrier, vec_sync_notify, vec_sync_wait
    from cannbotdsl.ring_buffer import RingBuffer
    from cannbotdsl.tensor import from_tensor, make_layout, make_pointer, make_tensor, tile_slice

    from ..comm.config import (
        ARRIVE_OFFSET,
        CACHE_LINE_BYTES,
        DATA_OFFSET,
        DONE_OFFSET,
        FLAG_ROW_BYTES,
        NUM_SLOTS,
        SLOT_BYTES,
        WINDOW_BYTES,
        WORLD_SIZE,
        slot_index,
    )
    from ..comm.ubmem_dsl import _counter, _peer_table, _poll_peers, _publish

    assert NUM_SLOTS == 8 and SLOT_BYTES >= 2 * S * C
    ordered = bool(local and sharded)
    senders = 1 if ordered else WORLD_SIZE
    assert CACHE_LINE_BYTES == 64 and FLAG_ROW_BYTES == WORLD_SIZE * 64
    width = C if local else V
    num_aic = grid.num_aic
    waves = grid.markov_waves
    aivs_p = grid.num_aiv // WORLD_SIZE
    pack_size = ((C // 32 + aivs_p - 1) // aivs_p) * 32
    ctrl_mask = (1 << 56) | (1 << 48)

    @kernel(schedmode=1)
    def _r28_markov_sync(
        x: Tensor,
        w1: Tensor,
        w2: Tensor,
        meta: Tensor,
        noise: Tensor,
        cache: dt.uint64,
        stride0: dt.int64,
        stride1: dt.int64,
        out: Tensor,
        embeds: Tensor,
        red: Tensor,
        window: Tensor,
        rid: dt.uint64,
    ):
        core = dt.int64(get_block_idx())
        sub = dt.int64(get_subblock_id())
        rank = dt.int64(rid)
        set_mmad_direction("n")
        ep = RingBuffer(MemLoc.UB, dt.float32, make_layout((16, 128)), depth=2)
        s_emb = BlockSync("all_vec_to_cube", flag_id=MARKOV_EMB_READY)
        s_red = BlockSync("all_vec_to_vec", flag_id=MARKOV_REDUCE_SYNC)
        s_next = BlockSync("all_vec_to_vec", flag_id=MARKOV_NEXT_SYNC)

        if is_aic():
            a = Buffer(MemLoc.L1, dt.bfloat16, make_layout((16, R)))
            b = Buffer(MemLoc.L1, dt.bfloat16, make_layout((512, R)))
            ax = Buffer(MemLoc.L0A, dt.bfloat16, make_layout((16, 128)))
            ay = Buffer(MemLoc.L0A, dt.bfloat16, make_layout((16, 128)))
            bx = RingBuffer(MemLoc.L0B, dt.bfloat16, make_layout((128, 128)), depth=2)
            acc = Buffer(MemLoc.L0C, dt.float32, make_layout((16, 128)))
            # The first four lanes of a 28-Cube grid must alternate between two weights.
            if d.const_expr(waves == 1):
                if d.const_expr(num_aic == 32) or core < 32:
                    start = core * 512 if core < 31 else dt.int64(C - 512)
                    mem_copy(b, w2[start : start + 512, 0:R], options=copy_options(l2_cache_ctl=2))
            for step in d.range(S):
                if d.const_expr(ordered):
                    if step == 0:
                        row0 = dt.int64(scalar.load_bypass(meta.ptr(0)))
                        mem_copy(a[:1, None], w1[row0 : row0 + 1, 0:R], options=copy_options(l2_cache_ctl=2))
                    else:
                        s_emb.wait(PIPE.MTE2)
                        mem_copy(a[:1, None], embeds[step : step + 1, 0:R], options=copy_options(l2_cache_ctl=2))
                else:
                    s_emb.wait(PIPE.MTE2)
                    mem_copy(a[:1, None], embeds[step : step + 1, 0:R], options=copy_options(l2_cache_ctl=2))
                mem_copy(ax, tile_slice(a, (16, 128), (0, 0)))
                mem_copy(ay, tile_slice(a, (16, 128), (0, 1)))
                for wave in range_constexpr(waves):
                    owner = core + wave * num_aic
                    if d.const_expr(num_aic == 32) or owner < 32:
                        if d.const_expr(waves > 1):
                            start = owner * 512 if owner < 31 else dt.int64(C - 512)
                            mem_copy(b, w2[start : start + 512, 0:R], options=copy_options(l2_cache_ctl=2))
                        for t in d.range(4):
                            mem_copy(bx.next_write(), tile_slice(b, (128, 128), (t, 0)))
                            matmul(acc, ax, bx.next_read(), init=True, unit_flag=2)
                            mem_copy(bx.next_write(), tile_slice(b, (128, 128), (t, 1)))
                            matmul(acc, ay, bx.next_read(), init=False, unit_flag=3)
                            dst = ep.next_write()
                            mem_copy(dst[:1, None], acc[:1, None], options=copy_options(unit_flag=3))
                        cube_pipe_barrier(PIPE.ALL)

        if is_aiv():
            saved = get_ctrl()
            set_ctrl(saved & ~ctrl_mask)
            aiv = core * 2 + sub
            epoch = scalar.load_bypass(_counter(window).ptr(0))
            slot = slot_index(dt.int64(epoch))
            arrive = ARRIVE_OFFSET + slot * FLAG_ROW_BYTES
            done = DONE_OFFSET + slot * FLAG_ROW_BYTES
            area = DATA_OFFSET + slot * SLOT_BYTES
            tag14 = (epoch & dt.uint64(0x1FFF)) | dt.uint64(0x2000)
            peers = Buffer(MemLoc.UB, dt.uint64, make_layout((WORLD_SIZE,)))
            mem_copy(from_tensor(peers, dt.uint32, make_layout((2 * WORLD_SIZE,))), _peer_table(window))
            ids = Buffer(MemLoc.UB, dt.int32, make_layout((8,)))
            mem_copy(ids, meta)
            vec_pipe_barrier(PIPE.ALL)
            tok = dt.int64(ids[0])
            row = dt.int64(ids[1])
            temp = from_tensor(ids, dt.float32, make_layout((8,)))[2]
            inv = dt.float32(1.0) / temp if temp > dt.float32(0.0) else dt.float32(1.0)
            e = Buffer(MemLoc.UB, dt.bfloat16, make_layout((256,)))
            logits = Buffer(MemLoc.UB, dt.bfloat16, make_layout((512,)))
            rng = Buffer(MemLoc.UB, dt.float32, make_layout((512,)))
            scores_bf16 = Buffer(MemLoc.UB, dt.bfloat16, make_layout((waves * 512,)))
            best = Buffer(MemLoc.UB, dt.float32, make_layout((64,)))
            keys = Buffer(MemLoc.UB, dt.int32, make_layout((64,)))
            pair = Buffer(MemLoc.UB, dt.float32, make_layout((8,)))
            pair_u32 = from_tensor(pair, dt.uint32, make_layout((8,)))
            inbox = Buffer(MemLoc.UB, dt.uint64, make_layout((64,)))
            all_pairs = Buffer(MemLoc.UB, dt.float32, make_layout((256,)))
            if d.const_expr(ordered):
                # Word 7 of our own line is private to the local sender. Toggle
                # only on real uses of this slot, even after sparse collectives.
                tag = dt.int64(1)
                if aiv == 1:
                    phase = from_tensor(
                        window, dt.uint64, make_layout((1,)), offset=arrive + rank * CACHE_LINE_BYTES + 56
                    )
                    if scalar.load_bypass(phase.ptr(0)) == dt.uint64(1):
                        tag = dt.int64(2)
                    scalar.vec_store_bypass(phase.ptr(0), dt.uint64(tag))
                    scalar.data_barrier(scope="gm")
            # Embed zero is still required as an output for the confidence head.
            if sub == 1 and core == 0:
                mem_copy(e, w1[tok : tok + 1, 0:R].reshape(R))
                vec_pipe_barrier(PIPE.ALL)
                mem_copy(embeds[0:1, 0:R].reshape(R), e, options=copy_options(l2_cache_ctl=1))
                vec_pipe_barrier(PIPE.MTE3)
            if d.const_expr(not ordered):
                s_emb.arrive(PIPE.MTE3)

            # Hide next-slot DONE release check in Step 0 on idle sub==1 cores 1..WORLD_SIZE-1!
            if d.const_expr(sharded):
                if sub == 1 and core >= 1 and core < WORLD_SIZE:
                    previous = dt.uint64(0)
                    if epoch >= dt.uint64(NUM_SLOTS):
                        previous = epoch - dt.uint64(NUM_SLOTS - 1)
                    p_rel = (rank + core) % WORLD_SIZE
                    rel_p = from_tensor(
                        window,
                        dt.uint64,
                        make_layout((1,)),
                        offset=DONE_OFFSET + slot_index(slot + 1) * FLAG_ROW_BYTES + p_rel * CACHE_LINE_BYTES,
                    ).ptr(0)
                    rdy_rel = dt.int32(0)
                    while rdy_rel == 0:
                        if scalar.load_bypass(rel_p) >= previous:
                            rdy_rel = dt.int32(1)
                        else:
                            until = get_system_cycle() + pause
                            while get_system_cycle() < until:
                                pass

            for step in d.range(S):
                if sub == 0:
                    for wave in range_constexpr(waves):
                        owner = core + wave * num_aic
                        if d.const_expr(num_aic == 32) or owner < 32:
                            start = owner * 512 if owner < 31 else dt.int64(C - 512)
                            z = from_tensor(scores_bf16, dt.bfloat16, make_layout((512,)), offset=wave * 1024)
                            xcol = start
                            if d.const_expr(not local):
                                xcol = xcol + rank * C
                            mem_copy(logits, x[step : step + 1, xcol : xcol + 512].reshape(512))
                            if temp > dt.float32(0.0):
                                mem_copy(rng, noise[step : step + 1, start : start + 512].reshape(512))
                            with vf(mode="simd"):
                                fm = reg.full_mask()
                                reg.vstore(best, 0, reg.vdups(dt.float32(-3.4028234e38), dtype=dt.float32), fm)
                                reg.vstore(keys, 0, reg.vdups(dt.int32(0), dtype=dt.int32), fm)
                                reg.vmem_bar(mode="vst_vld")
                            vec_sync_notify(PIPE.MTE2, PIPE.V, 0)
                            vec_sync_wait(PIPE.MTE2, PIPE.V, 0)
                            for t in d.range(4):
                                y = from_tensor(ep.next_read(), dt.float32, make_layout((128,)))
                                with vf(mode="simd"):
                                    fm = reg.full_mask()
                                    bv = reg.vload(best, 0)
                                    bi = reg.vload(keys, 0)
                                    for j in range_constexpr(2):
                                        col = t * 128 + j * 64
                                        raw = reg.vload_unpack(logits, col, unpack_mode=reg.UnpackMode.B16_TO_B32)
                                        bias = reg.vcast(
                                            reg.vload(y, j * 64), dt.bfloat16, mask=fm, rounding=RoundingMode.RN
                                        )
                                        v = reg.vadd(
                                            reg.vcast(raw, dt.float32, mask=fm),
                                            reg.vcast(bias, dt.float32, mask=fm),
                                            mask=fm,
                                        )
                                        rounded = reg.vcast(v, dt.bfloat16, mask=fm, rounding=RoundingMode.RN)
                                        reg.vstore_pack(z, col, rounded, fm, pack_mode=reg.PackMode.B32_TO_B16)
                                        score = reg.vcast(rounded, dt.float32, mask=fm)
                                        if temp > dt.float32(0.0):
                                            score = reg.vadd(
                                                reg.vmuls(score, inv, mask=fm), reg.vload(rng, col), mask=fm
                                            )
                                        take = reg.vgt(score, bv, mask=fm)
                                        ix = reg.varange(dt.int32(col), dt.int32)
                                        bi = reg.vselect(ix, bi, cond_mask=take)
                                        bv = reg.vselect(score, bv, cond_mask=take)
                                    reg.vstore(best, 0, bv, fm)
                                    reg.vstore(keys, 0, bi, fm)
                                    reg.vmem_bar(mode="vst_vld")
                            with vf(mode="simd"):
                                fm = reg.full_mask()
                                scores = reg.vload(best, 0)
                                peak = reg.vdup(reg.vreduce_max(scores, mask=fm), mask=fm)
                                invalid = reg.vdups(dt.int32(512), dtype=dt.int32)
                                picks = reg.vselect(
                                    reg.vload(keys, 0), invalid, cond_mask=reg.veq(scores, peak, mask=fm)
                                )
                                pick = reg.vreduce_min(picks, mask=fm)
                                reg.vstore_first(pair, 0, peak)
                                offset = reg.vadds(pick, dt.int32(start + rank * C), mask=fm)
                                reg.vstore_first(pair, 1, reg.vcast(offset, dt.float32, mask=fm))
                                reg.vmem_bar(mode="vst_vld")
                            vec_sync_notify(PIPE.V, PIPE.MTE3, 1)
                            vec_sync_wait(PIPE.V, PIPE.MTE3, 1)
                            line = from_tensor(red, dt.float32, make_layout((8,)), offset=owner * 32)
                            mem_copy(line, pair, options=copy_options(l2_cache_ctl=1))
                            vec_pipe_barrier(PIPE.MTE3)

                # Release argmax immediately BEFORE hist/window 1KB HBM write!
                s_red.arrive(PIPE.MTE3)
                s_red.wait(PIPE.MTE2)

                if sub == 0:
                    # Overlap 1KB HBM cache/window write 100% with sub==1 8-rank argmax!
                    for wave in range_constexpr(waves):
                        owner = core + wave * num_aic
                        if d.const_expr(num_aic == 32) or owner < 32:
                            start = owner * 512 if owner < 31 else dt.int64(C - 512)
                            z = from_tensor(scores_bf16, dt.bfloat16, make_layout((512,)), offset=wave * 1024)
                            if d.const_expr(sharded):
                                if row >= 0:
                                    addr = (
                                        dt.int64(cache)
                                        + row * stride0
                                        + dt.int64(step) * stride1
                                        + (rank * C + start) * 2
                                    )
                                    hist = make_tensor(make_pointer(dt.bfloat16, addr, MemLoc.GM), make_layout((512,)))
                                    if owner == 31:
                                        mem_copy(hist[224:512], z[224:512])
                                    else:
                                        mem_copy(hist, z)
                            else:
                                dest = from_tensor(
                                    window, dt.bfloat16, make_layout((512,)), offset=area + (step * C + start) * 2
                                )
                                if owner == 31:
                                    mem_copy(dest[224:512], z[224:512], options=copy_options(l2_cache_ctl=4))
                                else:
                                    mem_copy(dest, z, options=copy_options(l2_cache_ctl=4))
                            vec_pipe_barrier(PIPE.MTE3)
                else:
                    if core < senders:
                        mem_copy(all_pairs, red, options=copy_options(l2_cache_ctl=2))
                        vec_pipe_barrier(PIPE.ALL)
                        with vf(mode="simd"):
                            active = reg.create_mask("vl32", elem_bits=32)
                            off = reg.vmuls(reg.varange(dt.int32(0), dt.int32), dt.int32(8), mask=active)
                            vals = reg.vgather(all_pairs, reg.vreinterpret(off, dt.uint32), mask=active)
                            nxt = reg.vadds(off, dt.int32(1), mask=active)
                            indices = reg.vgather(all_pairs, reg.vreinterpret(nxt, dt.uint32), mask=active)
                            top = reg.vdup(reg.vreduce_max(vals, mask=active), mask=active)
                            huge = reg.vdups(dt.float32(129280.0), dtype=dt.float32)
                            valid = reg.vselect(indices, huge, cond_mask=reg.veq(vals, top, mask=active))
                            reg.vstore_first(pair, 0, top)
                            reg.vstore_first(pair, 1, reg.vreduce_min(valid, mask=active))
                            reg.vmem_bar(mode="vst_vld")
                        vec_pipe_barrier(PIPE.ALL)
                        if d.const_expr(ordered):
                            # Both aligned halves carry a generation. With equal
                            # generations, unsigned comparison orders by FP32 score,
                            # then by smaller global token ID. Treat signed zeros alike.
                            bits = from_tensor(pair, dt.uint32, make_layout((8,)))[0]
                            if bits == dt.uint32(2147483648):
                                bits = dt.uint32(0)
                            order_key = bits ^ dt.uint32(2147483648)
                            if bits >> 31 != dt.uint32(0):
                                order_key = bits ^ dt.uint32(4294967295)
                            reverse_id = dt.uint32(131071) - dt.uint32(dt.int32(pair[1]))
                            # Nibbles 6 and 7 on both halves cannot match a zero header,
                            # a previous positive token (R22) or R27D's high-bit-set epoch.
                            stamp = dt.uint64(tag + 5) << 28
                            generation = stamp | (stamp << 32)
                            check = (dt.uint64(15) << 60) | (dt.uint64(15) << 28)
                            upper = dt.uint64(order_key >> 4) << 32
                            lower = dt.uint64(((order_key & dt.uint32(15)) << 17) | reverse_id)
                            word = generation | upper | lower
                            field = (dt.int64(step) + 1) * 8
                            for hop in range_constexpr(1, 8):
                                peer = (hop + rank) % 8
                                remote = dt.int64(peers[peer]) + rank * CACHE_LINE_BYTES + field
                                msg = make_tensor(
                                    make_pointer(dt.uint64, remote + arrive, MemLoc.GM), make_layout((1,))
                                )
                                scalar.vec_store_bypass(msg.ptr(0), word)
                            scalar.data_barrier(scope="gm")
                            ready = dt.int32(0)
                            packed_max = word
                            while ready == 0:
                                vec_pipe_barrier(PIPE.ALL)
                                mem_copy(
                                    from_tensor(inbox, dt.uint32, make_layout((128,))),
                                    from_tensor(window, dt.uint32, make_layout((128,)), offset=arrive),
                                    options=copy_options(l2_cache_ctl=4),
                                )
                                vec_pipe_barrier(PIPE.ALL)
                                # A stale word must never survive a retry, even if it was larger.
                                packed_max = word
                                mismatch = dt.uint64(0)
                                for hop in range_constexpr(1, 8):
                                    peer = (rank + hop) % 8
                                    candidate = inbox[peer * 8 + 1 + step]
                                    mismatch = mismatch | (candidate ^ generation)
                                    if candidate > packed_max:
                                        packed_max = candidate
                                if (mismatch & check) == dt.uint64(0):
                                    ready = dt.int32(1)
                            tok = dt.int64(131071) - dt.int64(packed_max & dt.uint64(131071))
                        else:
                            peak_bits = dt.uint64(pair_u32[0])
                            chosen_i = dt.int64(dt.int32(pair[1]))
                            # Single atomic 64-bit packet: [63:50]=tag14 | [49:32]=idx18 | [31:0]=peak_f32!
                            pkt = (tag14 << 50) | ((dt.uint64(chosen_i) & dt.uint64(0x3FFFF)) << 32) | peak_bits
                            field = (dt.int64(step) + 1) * 8
                            if core != 0:
                                peer = (core + rank) % WORLD_SIZE
                                remote = dt.int64(peers[peer]) + arrive + rank * CACHE_LINE_BYTES + field
                                scalar.vec_store_bypass(
                                    make_tensor(make_pointer(dt.uint64, remote, MemLoc.GM), make_layout((1,))).ptr(0),
                                    pkt,
                                )
                                scalar.data_barrier(scope="gm")
                            else:
                                high = pair[0]
                                tok = chosen_i
                                for p_step in range_constexpr(1, WORLD_SIZE):
                                    p = (rank + p_step) % WORLD_SIZE
                                    ap = from_tensor(
                                        window,
                                        dt.uint64,
                                        make_layout((1,)),
                                        offset=arrive + p * CACHE_LINE_BYTES + field,
                                    ).ptr(0)
                                    w_in = dt.uint64(0)
                                    rdy_p = dt.int32(0)
                                    while rdy_p == 0:
                                        w_in = scalar.load_bypass(ap)
                                        if (w_in >> 50) == tag14:
                                            rdy_p = dt.int32(1)
                                        else:
                                            until = get_system_cycle() + pause
                                            while get_system_cycle() < until:
                                                pass
                                    p_idx = dt.int64((w_in >> 32) & dt.uint64(0x3FFFF))
                                    pair_u32[2] = dt.uint32(w_in & dt.uint64(0xFFFFFFFF))
                                    scalar.data_barrier(scope="ub")
                                    p_val = pair[2]
                                    if p_val > high or (p_val == high and p_idx < tok):
                                        high = p_val
                                        tok = p_idx
                        if core == 0:
                            if d.const_expr(wide):
                                scalar.vec_store_bypass(out.ptr(step), dt.int64(tok))
                            else:
                                scalar.vec_store_bypass(out.ptr(step), dt.int32(tok))
                            # Publish the chosen row before the next Cube read.
                            if step + 1 < S:
                                mem_copy(e, w1[tok : tok + 1, 0:R].reshape(R))
                                vec_pipe_barrier(PIPE.ALL)
                                mem_copy(
                                    embeds[step + 1 : step + 2, 0:R].reshape(R), e, options=copy_options(l2_cache_ctl=1)
                                )
                                vec_pipe_barrier(PIPE.MTE3)
                if step + 1 < S:
                    s_emb.arrive(PIPE.MTE3)
                    s_next.arrive(PIPE.MTE3)
                    s_next.wait(PIPE.MTE2)

            if d.const_expr(sharded):
                # Zero 6th cross-island ARRIVE! Just local sync + parallel DONE publish + epoch++!
                s_next.arrive(PIPE.MTE3)
                s_next.wait(PIPE.MTE2)
                if sub == 1 and core == 0:
                    scalar.vec_store_bypass(_counter(window).ptr(0), epoch + dt.uint64(1))
                    scalar.data_barrier(scope="gm")
                elif sub == 1 and core >= 1 and core < WORLD_SIZE:
                    p_d = (rank + core) % WORLD_SIZE
                    d_addr = dt.int64(peers[p_d]) + done + rank * CACHE_LINE_BYTES
                    scalar.vec_store_bypass(
                        make_tensor(make_pointer(dt.uint64, d_addr, MemLoc.GM), make_layout((1,))).ptr(0), epoch
                    )
                    scalar.data_barrier(scope="gm")
            else:
                s_next.arrive(PIPE.MTE3)
                s_next.wait(PIPE.MTE2)
                if aiv == 0:
                    _publish(peers, rank, arrive, epoch)
                    _poll_peers(window, rank, arrive, slot_index(slot + 1), epoch, pause)
                s_next.arrive(PIPE.MTE3)
                s_next.wait(PIPE.MTE2)
                if row >= 0:
                    peer = (aiv // aivs_p + rank) % WORLD_SIZE
                    stripe = aiv % aivs_p
                    lo = (stripe * 505 // aivs_p) * 32
                    hi = ((stripe + 1) * 505 // aivs_p) * 32
                    src = make_tensor(
                        make_pointer(dt.bfloat16, dt.int64(peers[peer]) + area + lo * 2, MemLoc.GM),
                        make_layout((S, hi - lo), stride=(C, 1)),
                    )
                    dst = make_tensor(
                        make_pointer(dt.bfloat16, dt.int64(cache) + row * stride0 + (peer * C + lo) * 2, MemLoc.GM),
                        make_layout((S, hi - lo), stride=(stride1 // 2, 1)),
                    )
                    pack = Buffer(MemLoc.UB, dt.bfloat16, make_layout((S * pack_size,)))
                    tiles = from_tensor(pack, dt.bfloat16, make_layout((S, hi - lo)))
                    mem_copy(tiles, src, options=copy_options(l2_cache_ctl=4))
                    mem_copy(dst, tiles)
                    vec_pipe_barrier(PIPE.MTE3)
                s_red.arrive(PIPE.MTE3)
                s_red.wait(PIPE.MTE2)
                if aiv == 0:
                    _publish(peers, rank, done, epoch)
                    scalar.vec_store_bypass(_counter(window).ptr(0), epoch + dt.uint64(1))
                    scalar.data_barrier(scope="gm")
            set_ctrl(saved)

    @host
    def launch_fast(
        x: Tensor,
        w1: Tensor,
        w2: Tensor,
        meta: Tensor,
        noise: Tensor,
        cache: dt.uint64,
        stride0: dt.int64,
        stride1: dt.int64,
        out: Tensor,
        embeds: Tensor,
        red: Tensor,
        window: Tensor,
        rid: dt.uint64,
    ):
        _r28_markov_sync[num_aic](x, w1, w2, meta, noise, cache, stride0, stride1, out, embeds, red, window, rid)

    return d.compile(
        launch_fast,
        d.TensorSpec((S, width), dt.bfloat16),
        d.TensorSpec((V, R), dt.bfloat16),
        d.TensorSpec((C, R), dt.bfloat16, storage_format="nz"),
        d.TensorSpec((8,), dt.int32),
        d.TensorSpec((S, C), dt.float32),
        dt.uint64,
        dt.int64,
        dt.int64,
        d.TensorSpec((S,), dt.int64 if wide else dt.int32),
        d.TensorSpec((S, R), dt.bfloat16),
        d.TensorSpec((256,), dt.float32),
        d.TensorSpec((WINDOW_BYTES,), dt.uint8),
        dt.uint64,
    )


def pack_markov_weight(weight: torch.Tensor, rank: int) -> torch.Tensor:
    """Pack this rank's [16160,256] BF16 NZ shard from a full ND [129280,256] table."""
    import torch_npu

    check_device(weight)
    check_tensor(weight, (V, R), torch.bfloat16)
    if not 0 <= rank < 8 or torch.npu.is_current_stream_capturing():
        raise ValueError("Pack a valid TP8 rank outside graph capture")
    # Format conversion needs a fresh, zero-offset allocation on every rank.
    shard = weight.narrow(0, rank * C, C).clone(memory_format=torch.contiguous_format)
    return torch_npu.npu_format_cast(shard, 29)


def run_swa_plan5(
    slots: torch.Tensor,
    cu: torch.Tensor,
    positions: torch.Tensor,
    seq: torch.Tensor,
    coords: torch.Tensor,
    flat: torch.Tensor,
    indices: torch.Tensor,
    lengths: torch.Tensor,
    rope_tables: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    rope_rows: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    plan: torch.Tensor,
    table: torch.Tensor,
    *,
    page_size: int,
    rank: int = 0,
    cache_rows: int = 0,
    idx_mapping: torch.Tensor | None = None,
    sample_positions: torch.Tensor | None = None,
    previous: torch.Tensor | None = None,
    temperature: torch.Tensor | None = None,
    seeds: torch.Tensor | None = None,
    meta_out: torch.Tensor | None = None,
    noise_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Write five SWA rows and one 1024-element plan, optionally generating sampling noise.

    Each RoPE table stores 64 contiguous elements per position. Supply all
    sampling inputs for a single unmapped request to fuse the RNG work.
    """
    prep = idx_mapping is not None
    operands = (idx_mapping, sample_positions, previous, temperature, seeds)
    if len(rope_tables) != 4 or len(rope_rows) != 4 or page_size <= 0 or not 0 <= rank < 8:
        raise ValueError("Expected four RoPE pairs of inputs/outputs and a valid TP8 rank")
    check_device(
        slots, cu, positions, seq, coords, flat, indices, lengths, *rope_tables, *rope_rows, plan, table, *operands
    )
    n = rope_tables[0].shape[0]
    if (
        cu.numel() < 2
        or seq.numel() < 1
        or plan.numel() != 1024
        or table.shape != (6, 1024)
        or table.dtype != plan.dtype
        or n <= 0
        or any(t.numel() != n * 64 for t in rope_tables)
        or any(t.numel() != 5 * 64 for t in rope_rows)
    ):
        raise ValueError("Invalid SWA or RoPE table geometry")
    for t in (cu, seq, *rope_tables, *rope_rows, plan, table):
        check_tensor(t)
    check_tensor(slots, (5,))
    check_tensor(positions, (5,))
    check_tensor(coords, (5, 2), torch.int32)
    check_tensor(flat, (5,), torch.int64)
    check_tensor(indices, (5, 1, 256))
    check_tensor(lengths, (5, 1))
    args = (
        slots,
        cu,
        positions,
        seq,
        coords,
        flat,
        indices,
        lengths,
        *rope_tables,
        *rope_rows,
        plan,
        table,
        page_size,
        n,
    )
    if not prep:
        if any(t is not None for t in operands):
            raise ValueError("Incomplete Markov preparation inputs")
        _opt65_swa_plan5[(12,)](*args, None, None, None, None, None, None, None, 0, 0, 0, False)
        return None
    if (
        temperature is None
        or seeds is None
        or previous is None
        or sample_positions is None
        or cache_rows <= 0
        or sample_positions.numel() < 5
        or not previous.numel()
        or not idx_mapping.numel()
    ):
        raise ValueError("Markov preparation needs five positions, one token, request, seeds and temperatures")
    for t in operands:
        check_tensor(t)
    nreq = min(cache_rows, temperature.numel(), seeds.numel())
    meta = slots.new_empty(8, dtype=torch.int32) if meta_out is None else meta_out
    noise = slots.new_empty((S, C), dtype=torch.float32) if noise_out is None else noise_out
    _opt65_swa_plan5[(52,)](
        *args, *operands, meta, noise, rank, nreq, cache_rows, True, has_auto_blockify_blacklist_op=True
    )
    return meta, noise


def run_tp8_dspark_markov_chain(
    logits: torch.Tensor,
    w1: torch.Tensor,
    w2_nz: torch.Tensor,
    idx_mapping: torch.Tensor,
    positions: torch.Tensor,
    previous: torch.Tensor,
    draft_tokens: torch.Tensor,
    ubmem_ctx: UbMemWindowContext,
    *,
    draft_logits: torch.Tensor | None = None,
    row_mapping: torch.Tensor | None = None,
    temperature: torch.Tensor | None = None,
    seeds: torch.Tensor | None = None,
    sharded: bool = False,
    prepared: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor | None:
    """Write five sampled tokens, returning [1,5,256] BF16 Markov embeddings.

    Logits are contiguous BF16 [5,16160] or [5,129280]. For sharded cache
    writes, only this rank's columns of [requests,5,129280] are current.
    A prepared pair must come from run_swa_plan5 for this step and rank.
    """
    check_device(
        logits, w1, w2_nz, idx_mapping, positions, previous, draft_tokens, draft_logits, row_mapping, temperature, seeds
    )
    local = logits.shape == (S, C)
    check_tensor(logits, (S, C if local else V), torch.bfloat16)
    check_tensor(w1, (V, R), torch.bfloat16)
    check_tensor(w2_nz, (C, R), torch.bfloat16, contiguous=False)
    check_tensor(draft_tokens, (S,))
    if draft_tokens.dtype not in (torch.int32, torch.int64):
        raise TypeError("Expected five contiguous int32 or int64 output IDs")
    if min(idx_mapping.numel(), previous.numel()) < 1 or positions.numel() < S:
        raise ValueError("Missing sample mapping, previous token or sample positions")
    for value in (idx_mapping, previous, positions, row_mapping, temperature, seeds):
        if value is not None:
            check_tensor(value)
    if sharded and (not local or draft_logits is None):
        raise ValueError("Sharded Markov sampling requires local logits and a persistent cache")
    if draft_logits is not None:
        check_tensor(draft_logits, (draft_logits.shape[0], S, V), torch.bfloat16, contiguous=False)
        if (
            draft_logits.stride(2) != 1
            or draft_logits.stride(1) < V
            or draft_logits.stride(0) < S * draft_logits.stride(1)
        ):
            raise ValueError("Draft cache requires disjoint rows with unit vocabulary stride")
    random = temperature is not None
    if random != (seeds is not None) or (random and draft_logits is None):
        raise ValueError("Stochastic sampling requires a cache, temperatures and seeds")
    mapped = row_mapping is not None
    rows = row_mapping if mapped else idx_mapping
    cache = draft_logits if draft_logits is not None else logits
    nrow = cache.shape[0] if draft_logits is not None else 0
    nreq = rows.numel() if mapped else (nrow if draft_logits is not None else 2**31 - 1)
    if random:
        nreq = min(nreq, temperature.numel(), seeds.numel())
    if prepared is not None:
        if mapped or not random:
            raise ValueError("Fused SWA preparation requires unmapped stochastic sampling")
        meta, noise = prepared
        check_device(logits, meta, noise)
        check_tensor(meta, (8,), torch.int32)
        check_tensor(noise, (S, C), torch.float32)
    else:
        meta = logits.new_empty(8, dtype=torch.int32)
        noise = logits.new_empty((S, C), dtype=torch.float32)
        _prepare[(40 if random else 1,)](
            idx_mapping,
            positions,
            previous,
            temperature if random else noise,
            seeds if random else previous,
            rows,
            meta,
            noise,
            ubmem_ctx.rank,
            nreq,
            nrow,
            mapped,
            random,
            2048,
            has_auto_blockify_blacklist_op=True,
        )
    wide = sharded and draft_tokens.dtype == torch.int64
    dest = draft_tokens if wide or draft_tokens.dtype == torch.int32 else logits.new_empty(S, dtype=torch.int32)
    embeds = logits.new_empty((S, R))
    red = logits.new_empty((256,), dtype=torch.float32)
    grid = stream_grid(torch.npu.current_stream())
    program = _compile(local, sharded, wide, ubmem_ctx.config.poll_pause_cycles, grid)
    ubmem_ctx.prepare_launch(logits, aic=grid.num_aic, aiv=grid.num_aiv)
    program(
        logits,
        w1,
        w2_nz,
        meta,
        noise,
        cache.data_ptr(),
        cache.stride(0) * 2,
        cache.stride(1) * 2,
        dest,
        embeds,
        red,
        ubmem_ctx.window,
        ubmem_ctx.rank,
    )
    if dest is not draft_tokens:
        draft_tokens.copy_(dest)
    return embeds.view(1, S, R)
