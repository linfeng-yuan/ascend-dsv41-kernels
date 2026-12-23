"""Zero-dependency, 0-ULP-preserving C++ microarchitecture optimizer for exported AscendC .asc units.

Validated on PoD .68 (8x Ascend 950DT, dav-3510, CANN 9.3.0.P253) across Track F
(head, tail, draft) and MIX LMHead units:
  1. dedup_vf           - Deduplicate structurally identical __simd_vf__ vector threads (I-cache).
  2. clear_unroll_warns - Replace ignored partial #pragma unroll K in VF loops with #pragma unroll 1
                          (eliminates all bisheng loop-unroll warnings without I-cache bloat).
  3. ubmem_ooo_fast     - Replace 8-peer / 7-peer statically unrolled UbMem pull blocks with compact
                          1-pass immediate-issue __builtin_ctz bitmask loops + hoisted flag base +
                          DSB_DDR, overlapping ready-peer MTE2 DMAs with straggler polling while
                          preserving deterministic UB reduction slots (0-ULP bit-exact).
  4. backoff            - Remove 32-tick / 8-tick asc_get_system_cycle() spin-wait sleep delays.
  5. g1g2_sync          - Narrow isolated UbMem Group 1/2 tail barriers (BAR.ALL -> MTE2->V EVENT_ID0)
                          and remove consecutive duplicate asc_sync() barriers.

Recommended companion bisheng compile flags (zero runtime dependency):
  -fomit-frame-pointer -fno-exceptions -fno-math-errno
"""

from __future__ import annotations

import argparse
import hashlib
import pathlib
import re
from collections.abc import Iterable

DEFAULT_PASSES: tuple[str, ...] = (
    "dedup_vf",
    "clear_unroll_warns",
    "ubmem_ooo_fast",
    "backoff",
    "g1g2_sync",
)

RECOMMENDED_CFLAGS: tuple[str, ...] = (
    "-fomit-frame-pointer",
    "-fno-exceptions",
    "-fno-math-errno",
)

_VF_DEF_RE = re.compile(r"^__simd_vf__\s+inline\s+void\s+(\w+)\((.*)\)\s*$")
_SSA_RE = re.compile(r"\b(buf|arg|v|t|mask|c|m|i|iter|sel|cmp|ld|vmask|r)\d+\b")
_PRAGMA_UNROLL_RE = re.compile(r"^(\s*)#pragma unroll (\d+)\s*$")
_VF_FOR_RE = re.compile(
    r"^(\s*)for\s*\(\s*int32_t\s+(\w+)\s*=\s*(\d+)\s*;\s*\2\s*<\s*(\d+)\s*;\s*"
    r"\2\s*=\s*\(int32_t\)\(\(uint32_t\)\2\s*\+\s*\(uint32_t\)(\d+)\)\s*\)\s*\{\s*$"
)
_BACKOFF_RE = re.compile(
    r"(\s*)int64_t (s\d+) = asc_get_system_cycle\(\);\n"
    r"\1int64_t (t\d+) = \(int64_t\)\(\(uint64_t\)\2 \+ \(uint64_t\)(32|8)\);\n"
    r"\1while \(true\) \{\n"
    r"\1    int64_t (s\d+) = asc_get_system_cycle\(\);\n"
    r"\1    bool (cmp\d+) = \5 < \3;\n"
    r"\1    if \(!\6\) break;\n"
    r"\1\}"
)
_GRP1_START_RE = re.compile(
    r"^(\s*)int64_t (t\d+) = \(int64_t\)\(\(uint64_t\)(t\d+) \* \(uint64_t\)524288\);\s*$"
)
_GRP1_END_RE = re.compile(
    r"\(__ubuf__ uint8_t\*\)(\w+) \+ (13440|11200)\),\s*"
    r"\(__gm__ bfloat16_t\*\)\(\(__gm__ uint8_t\*\)(\w+) \+[^,]+,\s*1,\s*(\d+),"
)
_GRP2_START_RE = re.compile(r"^(\s*)int64_t (t\d+) = (arg\d+) \^ 1;\s*$")
_GRP2_END_RE = re.compile(
    r"\(__ubuf__ uint8_t\*\)(\w+) \+ t\d+\),\s*"
    r"\(__gm__ bfloat16_t\*\)\(\(__gm__ uint8_t\*\)(\w+) \+[^,]+,\s*1,\s*(\d+),"
)
_DUP_SYNC_RE = re.compile(r"(\s*)asc_sync\(\);\n\1asc_sync\(\);")
_G2_TAIL_RE = re.compile(
    r"(\s*)asc_sync_data_barrier\(mem_dsb_t::DSB_ALL\);\n"
    r"\1asc_sync_notify\(PIPE_S, PIPE_MTE2, EVENT_ID1\);\n"
    r"\1asc_sync_wait\(PIPE_S, PIPE_MTE2, EVENT_ID1\);\n"
    r"\1asc_sync\(\);\n"
    r"\1(asc_lock\(PIPE_V, \d+\);)"
)
_G1_TAIL_RE = re.compile(r"(\s*)asc_sync\(\);\n\1(asc_lock\(PIPE_V, 8\);)")


def pass_dedup_vf(src: str) -> tuple[str, dict[str, int]]:
    """Deduplicate structurally identical __simd_vf__ functions after SSA normalization."""
    lines = src.splitlines()
    vf_starts: list[tuple[int, str, str]] = []
    for i, line in enumerate(lines):
        match = _VF_DEF_RE.match(line)
        if match:
            vf_starts.append((i, match.group(1), match.group(2)))
    if not vf_starts:
        return src, {"dedup_vf_removed": 0, "dedup_vf_lines": 0}

    k_start = next((i for i, line in enumerate(lines) if line.startswith("__global__")), len(lines))
    canon: dict[str, str] = {}
    rename: dict[str, str] = {}
    remove_ranges: list[tuple[int, int]] = []

    for idx, (st, name, params) in enumerate(vf_starts):
        en = vf_starts[idx + 1][0] if idx + 1 < len(vf_starts) else k_start
        body_lines = lines[st + 1 : en]
        id_map: dict[str, str] = {}
        counter = [0]

        def norm_ident(
            m: re.Match[str],
            _map: dict[str, str] = id_map,
            _cnt: list[int] = counter,
        ) -> str:
            tok = m.group(0)
            if tok not in _map:
                _map[tok] = f"{m.group(1)}_{_cnt[0]}"
                _cnt[0] += 1
            return _map[tok]

        norm_p = _SSA_RE.sub(norm_ident, params)
        norm_b = _SSA_RE.sub(norm_ident, "\n".join(body_lines))
        digest = hashlib.sha256(f"{norm_p}\n{norm_b}".encode()).hexdigest()
        if digest in canon:
            rename[name] = canon[digest]
            remove_ranges.append((st, en))
        else:
            canon[digest] = name

    if not rename:
        return src, {"dedup_vf_removed": 0, "dedup_vf_lines": 0}

    keep = [True] * len(lines)
    removed_lines = 0
    for st, en in remove_ranges:
        for i in range(st, en):
            keep[i] = False
        removed_lines += en - st

    out = "\n".join(line for i, line in enumerate(lines) if keep[i]) + "\n"
    call_pat = re.compile(r"\b(" + "|".join(re.escape(k) for k in rename) + r")\b")
    out = call_pat.sub(lambda m: rename[m.group(1)], out)
    return out, {"dedup_vf_removed": len(rename), "dedup_vf_lines": removed_lines}


def pass_clear_unroll_warns(src: str) -> tuple[str, dict[str, int]]:
    """Replace ignored partial #pragma unroll K in __simd_vf__ with #pragma unroll 1."""
    lines = src.splitlines()
    k_start = next((i for i, line in enumerate(lines) if line.startswith("__global__")), len(lines))
    out: list[str] = []
    cleared = 0
    i = 0
    while i < len(lines):
        if i < k_start and lines[i].strip().startswith("#pragma unroll "):
            m_p = _PRAGMA_UNROLL_RE.match(lines[i])
            if m_p and i + 1 < k_start:
                factor = int(m_p.group(2))
                m_f = _VF_FOR_RE.match(lines[i + 1])
                if m_f and factor > 1:
                    lo, hi, step = int(m_f.group(3)), int(m_f.group(4)), int(m_f.group(5))
                    trips = (hi - lo + step - 1) // step
                    if trips > factor:
                        out.append(f"{m_p.group(1)}#pragma unroll 1")
                        cleared += 1
                        i += 1
                        continue
        out.append(lines[i])
        i += 1
    return "\n".join(out) + "\n", {"cleared_unroll_warns": cleared}


def pass_backoff(src: str, peer_backoff: int = 0, epoch_backoff: int = 0) -> tuple[str, dict[str, int]]:
    """Replace asc_get_system_cycle() spin-wait sleep delays (32 / 8 ticks) with tuned backoff."""
    counts = {"peer_32": 0, "epoch_8": 0}

    def repl(m: re.Match[str]) -> str:
        ind, s1, t1, val, s2, cmp1 = m.groups()
        if val == "32":
            counts["peer_32"] += 1
            nv = peer_backoff
        else:
            counts["epoch_8"] += 1
            nv = epoch_backoff
        if nv <= 0:
            return f"{ind}// asc-opt: backoff {val}->0"
        return (
            f"{ind}int64_t {s1} = asc_get_system_cycle();\n"
            f"{ind}int64_t {t1} = (int64_t)((uint64_t){s1} + (uint64_t){nv});\n"
            f"{ind}while (true) {{\n"
            f"{ind}    int64_t {s2} = asc_get_system_cycle();\n"
            f"{ind}    bool {cmp1} = {s2} < {t1};\n"
            f"{ind}    if (!{cmp1}) break;\n"
            f"{ind}}}"
        )

    return _BACKOFF_RE.sub(repl, src), counts


def _gm2ub_call(ind: str, buf_ub: str, ub_off_expr: str, gm_win: str, cbytes: int) -> str:
    return (
        f"{ind}                cannbotdsl_92::cannbotdsl_copy_gm2ub_align("
        f"(__ubuf__ bfloat16_t*)((__ubuf__ uint8_t*){buf_ub} + {ub_off_expr}), "
        f"(__gm__ bfloat16_t*)((__gm__ uint8_t*){gm_win} + (int64_t)_goff), "
        f"1, {cbytes}, 0, 0, false, static_cast<uint8_t>(4), (uint64_t)0, 0);\n"
    )


def pass_ubmem_ooo_fast(
    src: str,
    peer_backoff: int = 0,
    dsb_mode: str = "ddr",
) -> tuple[str, dict[str, int]]:
    """Convert statically unrolled 8-peer / 7-peer UbMem pulls into 1-pass ctz OOO bitmask loops."""
    lines = src.splitlines()
    dsb_expr = "mem_dsb_t::DSB_DDR" if dsb_mode == "ddr" else "mem_dsb_t::DSB_ALL"
    stats = {"ubmem_grp1": 0, "ubmem_grp2": 0, "ubmem_lines_saved": 0}
    i = 0
    out: list[str] = []

    while i < len(lines):
        m1 = _GRP1_START_RE.match(lines[i])
        if m1 and i + 285 < len(lines) and "(uint64_t)8704);" in lines[i + 1]:
            ind, t_base_var, t_slot = m1.groups()
            m_off = re.search(r"\+ \(uint64_t\)(t\d+)\);", lines[i + 2])
            m_vr = re.search(r"&(\w+)\[", lines[i + 7])
            m_exp = re.search(r"== (t\d+);", lines[i + 16])
            end1 = buf_ub = gm_win = cbytes = None
            for j in range(i + 200, min(len(lines), i + 320)):
                if ("+ 13440)," in lines[j] or "+ 11200)," in lines[j]) and "cannbotdsl_copy_gm2ub_align" in lines[j]:
                    mc = _GRP1_END_RE.search(lines[j])
                    if mc and lines[j + 1].strip() == "}":
                        buf_ub, gm_win, cbytes = mc.group(1), mc.group(3), int(mc.group(4))
                        end1 = j + 2
                        break
            if m_off and m_vr and m_exp and end1 is not None and buf_ub and gm_win and cbytes:
                t_off, vr, t_exp = m_off.group(1), m_vr.group(1), m_exp.group(1)
                bo = ""
                if peer_backoff > 0:
                    bo = (
                        f"{ind}        if (!_got) {{\n"
                        f"{ind}            int64_t _s0 = asc_get_system_cycle();\n"
                        f"{ind}            int64_t _t0 = (int64_t)((uint64_t)_s0 + (uint64_t){peer_backoff});\n"
                        f"{ind}            while (asc_get_system_cycle() < _t0) {{}}\n"
                        f"{ind}        }}\n"
                    )
                copy_stmt = _gm2ub_call(ind, buf_ub, f"(int64_t)(_p * {cbytes}u)", gm_win, cbytes)
                fp_expr = f"(__gm__ uint64_t*)(&{vr}[_fbase + ((uint64_t)_p << 13)])"
                fp_stmt = f"{ind}            __gm__ uint64_t* _fp = {fp_expr};\n"
                loop_code = (
                    f"{ind}// asc-opt: 1-pass ctz OOO 8-peer UbMem pull ({dsb_mode}, bo={peer_backoff})\n"
                    f"{ind}int64_t {t_base_var} = (int64_t)((uint64_t){t_slot} * (uint64_t)524288);\n"
                    f"{ind}{{\n"
                    f"{ind}    uint32_t _pend = 0xFFu;\n"
                    f"{ind}    uint64_t _gbase = (uint64_t){t_base_var} + 8704ULL + (uint64_t){t_off};\n"
                    f"{ind}    uint64_t _fbase = ((_gbase + {cbytes}ULL) >> 6) << 3;\n"
                    f"{ind}    while (_pend != 0u) {{\n"
                    f"{ind}        uint32_t _rem = _pend;\n"
                    f"{ind}        bool _got = false;\n"
                    f"{ind}        while (_rem != 0u) {{\n"
                    f"{ind}            uint32_t _p = static_cast<uint32_t>(__builtin_ctz(_rem));\n"
                    f"{ind}            _rem &= (_rem - 1u);\n"
                    f"{fp_stmt}"
                    f"{ind}            if ((int64_t)asc_load_dev(_fp) == {t_exp}) {{\n"
                    f"{ind}                uint64_t _goff = _gbase + ((uint64_t)_p << 16);\n"
                    f"{ind}                asc_sync_data_barrier({dsb_expr});\n"
                    f"{ind}                asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID1);\n"
                    f"{ind}                asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID1);\n"
                    f"{copy_stmt}"
                    f"{ind}                _pend ^= (1u << _p);\n"
                    f"{ind}                _got = true;\n"
                    f"{ind}            }}\n"
                    f"{ind}        }}\n"
                    f"{bo}"
                    f"{ind}    }}\n"
                    f"{ind}}}"
                )
                block_lines = loop_code.splitlines()
                out.extend(block_lines)
                stats["ubmem_grp1"] += 1
                stats["ubmem_lines_saved"] += (end1 - i) - len(block_lines)
                i = end1
                continue

        m2 = _GRP2_START_RE.match(lines[i])
        if (
            m2
            and i + 280 < len(lines)
            and "* (uint64_t)524288);" in lines[i + 1]
            and "+ (uint64_t)8704);" in lines[i + 2]
            # G2 starts at the 64 KiB peer stride. Other phases use the same XOR prefix.
            and "* (uint64_t)65536);" in lines[i + 3]
        ):
            ind, rank_var = m2.group(1), m2.group(3)
            m_slot2 = re.search(r"\(uint64_t\)(t\d+) \* \(uint64_t\)524288", lines[i + 1])
            m_off2 = re.search(r"\+ \(uint64_t\)(t\d+)\);", lines[i + 5])
            m_vr2 = re.search(r"&(\w+)\[", lines[i + 10])
            m_exp2 = re.search(r"== (t\d+);", lines[i + 19])
            end2 = buf_ub2 = gm_win2 = cbytes2 = None
            # Original units branch on a scalar (s), grid-stride units on
            # the logical owner loop index (i). Both dispatch seven peers.
            for j in range(i + 220, min(len(lines), i + 310)):
                if re.search(r"bool cmp\d+ = [si]\d+ < 7;", lines[j]):
                    for k in range(j - 1, j - 6, -1):
                        mc = _GRP2_END_RE.search(lines[k])
                        if mc:
                            buf_ub2, gm_win2, cbytes2 = mc.group(1), mc.group(2), int(mc.group(3))
                            end2 = j
                            break
                    break
            if m_slot2 and m_off2 and m_vr2 and m_exp2 and end2 is not None and buf_ub2 and gm_win2 and cbytes2:
                t_slot2, t_off2, vr2, t_exp2 = m_slot2.group(1), m_off2.group(1), m_vr2.group(1), m_exp2.group(1)
                bo = ""
                if peer_backoff > 0:
                    bo = (
                        f"{ind}        if (!_got) {{\n"
                        f"{ind}            int64_t _s1 = asc_get_system_cycle();\n"
                        f"{ind}            int64_t _t1 = (int64_t)((uint64_t)_s1 + (uint64_t){peer_backoff});\n"
                        f"{ind}            while (asc_get_system_cycle() < _t1) {{}}\n"
                        f"{ind}        }}\n"
                    )
                copy_stmt2 = _gm2ub_call(ind, buf_ub2, f"(int64_t)(_peer * {cbytes2}ULL)", gm_win2, cbytes2)
                fp_expr2 = f"(__gm__ uint64_t*)(&{vr2}[_fbase + (_peer << 13)])"
                fp_stmt2 = f"{ind}            __gm__ uint64_t* _fp = {fp_expr2};\n"
                loop_code = (
                    f"{ind}// asc-opt: 1-pass ctz OOO 7-peer UbMem pull ({dsb_mode}, bo={peer_backoff})\n"
                    f"{ind}{{\n"
                    f"{ind}    uint32_t _pend = 0xFEu;\n"
                    f"{ind}    uint64_t _gbase = ((uint64_t){t_slot2} * 524288ULL) + 8704ULL + (uint64_t){t_off2};\n"
                    f"{ind}    uint64_t _fbase = ((_gbase + {cbytes2}ULL) >> 6) << 3;\n"
                    f"{ind}    while (_pend != 0u) {{\n"
                    f"{ind}        uint32_t _rem = _pend;\n"
                    f"{ind}        bool _got = false;\n"
                    f"{ind}        while (_rem != 0u) {{\n"
                    f"{ind}            uint32_t _k = static_cast<uint32_t>(__builtin_ctz(_rem));\n"
                    f"{ind}            _rem &= (_rem - 1u);\n"
                    f"{ind}            uint64_t _peer = (uint64_t)({rank_var} ^ (int64_t)_k);\n"
                    f"{fp_stmt2}"
                    f"{ind}            if ((int64_t)asc_load_dev(_fp) == {t_exp2}) {{\n"
                    f"{ind}                uint64_t _goff = _gbase + (_peer << 16);\n"
                    f"{ind}                asc_sync_data_barrier({dsb_expr});\n"
                    f"{ind}                asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID1);\n"
                    f"{ind}                asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID1);\n"
                    f"{copy_stmt2}"
                    f"{ind}                _pend ^= (1u << _k);\n"
                    f"{ind}                _got = true;\n"
                    f"{ind}            }}\n"
                    f"{ind}        }}\n"
                    f"{bo}"
                    f"{ind}    }}\n"
                    f"{ind}}}"
                )
                block_lines = loop_code.splitlines()
                out.extend(block_lines)
                stats["ubmem_grp2"] += 1
                stats["ubmem_lines_saved"] += (end2 - i) - len(block_lines)
                i = end2
                continue

        out.append(lines[i])
        i += 1

    return "\n".join(out) + "\n", stats


def pass_g1g2_sync(src: str) -> tuple[str, dict[str, int]]:
    """Narrow isolated UbMem Group 1/2 tail barriers and remove duplicate consecutive asc_sync()."""
    stats = {"dup_sync_removed": 0, "g1_mte2_v": 0, "g2_mte2_v": 0}
    src, n_dup = _DUP_SYNC_RE.subn(r"\1asc_sync();", src)
    stats["dup_sync_removed"] = n_dup

    def r_g2(m: re.Match[str]) -> str:
        stats["g2_mte2_v"] += 1
        ind = m.group(1)
        return (
            f"{ind}asc_sync_data_barrier(mem_dsb_t::DSB_DDR);\n"
            f"{ind}asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);\n"
            f"{ind}asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);\n"
            f"{ind}{m.group(2)}"
        )

    src = _G2_TAIL_RE.sub(r_g2, src)

    def r_g1(m: re.Match[str]) -> str:
        stats["g1_mte2_v"] += 1
        ind = m.group(1)
        return (
            f"{ind}asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);\n"
            f"{ind}asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);\n"
            f"{ind}{m.group(2)}"
        )

    src = _G1_TAIL_RE.sub(r_g1, src)
    return src, stats


def optimize_source(
    src: str,
    passes: Iterable[str] = DEFAULT_PASSES,
    *,
    peer_backoff: int = 0,
    epoch_backoff: int = 0,
    dsb_mode: str = "ddr",
) -> tuple[str, dict[str, int]]:
    """Apply selected 0-ULP-preserving C++ optimization passes to a single .asc source string."""
    enabled = set(passes)
    report: dict[str, int] = {}
    if "dedup_vf" in enabled:
        src, st = pass_dedup_vf(src)
        report.update(st)
    if "clear_unroll_warns" in enabled:
        src, st = pass_clear_unroll_warns(src)
        report.update(st)
    if "ubmem_ooo_fast" in enabled:
        src, st = pass_ubmem_ooo_fast(src, peer_backoff=peer_backoff, dsb_mode=dsb_mode)
        report.update(st)
    if "backoff" in enabled:
        src, st = pass_backoff(src, peer_backoff=peer_backoff, epoch_backoff=epoch_backoff)
        report.update(st)
    if "g1g2_sync" in enabled:
        src, st = pass_g1g2_sync(src)
        report.update(st)
    return src, report


def _iter_inputs(path: pathlib.Path) -> list[pathlib.Path]:
    return sorted(path.glob("*.asc")) if path.is_dir() else [path]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Optimize exported AscendC .asc units (0-ULP preserving).")
    parser.add_argument("input", type=pathlib.Path, help="Input .asc file or directory of .asc files.")
    parser.add_argument("output", type=pathlib.Path, nargs="?", help="Output file/directory (omit with --in-place).")
    parser.add_argument("--in-place", action="store_true", help="Rewrite input file(s) in place.")
    parser.add_argument("--passes", default=",".join(DEFAULT_PASSES), help="Comma-separated pass list.")
    parser.add_argument("--peer-backoff", type=int, default=0)
    parser.add_argument("--epoch-backoff", type=int, default=0)
    parser.add_argument("--dsb", choices=["all", "ddr"], default="ddr")
    args = parser.parse_args(argv)

    if not args.in_place and args.output is None:
        parser.error("Specify output path or --in-place.")

    passes = tuple(x.strip() for x in args.passes.split(",") if x.strip())
    inputs = _iter_inputs(args.input)
    for src_path in inputs:
        dst_path = src_path if args.in_place else (args.output / src_path.name if args.input.is_dir() else args.output)
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        raw = src_path.read_text(encoding="utf-8")
        opt, rep = optimize_source(
            raw,
            passes,
            peer_backoff=args.peer_backoff,
            epoch_backoff=args.epoch_backoff,
            dsb_mode=args.dsb,
        )
        if src_path.stem.startswith("track_f_") and "ubmem_ooo_fast" in passes:
            if (rep["ubmem_grp1"], rep["ubmem_grp2"]) != (1, 1):
                raise ValueError(f"Incomplete Track F UbMem optimization in {src_path.name}: {rep}")
        dst_path.write_text(opt, encoding="utf-8", newline="\n")
        print(f"{src_path.name}: {len(raw.splitlines())} -> {len(opt.splitlines())} lines | {rep}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
