"""Offline only. Rebuild the checked-in 156 standalone AscendC units from the DSL specifications."""

import argparse
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

from standalone import public_header, standalone


class Captured(BaseException):
    """Stop after lowering, before invoking the DSL host compiler."""


def tensor_layouts(specs):
    def axes(values):
        return [value if isinstance(value, int) else None for value in values]

    return [[axes(s.shape), axes(s.stride)] if hasattr(s, "shape") else None for s in specs if s is not None]


def build_cases():
    import torch

    from dsv41_kernels._internal.core_grid import SUPPORTED_AIC, CoreGrid
    from dsv41_kernels.attention.qkv_prelude import compile_qkv_prelude
    from dsv41_kernels.attention.qli_cp8 import compile_qli_cp8
    from dsv41_kernels.attention.source_cache import compile_l20_source, compile_source_cache
    from dsv41_kernels.attention.source_consumer import compile_source_consumer
    from dsv41_kernels.attention.swa_kv import _compiled_ctx3_write
    from dsv41_kernels.comm.config import TAGGED_GATHER_BASE, WORLD_SIZE
    from dsv41_kernels.comm.ubmem_dsl import (
        compile_all_gather,
        compile_all_reduce,
        compile_large_all_gather_2d,
        compile_opt62,
        compile_zb_all_gather_2d,
    )
    from dsv41_kernels.engram import layer_dsl as engram_dsl
    from dsv41_kernels.fused_layer.compose import compile_fused_decode_layer
    from dsv41_kernels.fused_layer.group_compose import _compile_group_dsl, track_f_variants
    from dsv41_kernels.fused_layer.hc_pre_norm import compile_gate_hc, compile_initial_hc_pre_norm
    from dsv41_kernels.fused_layer.spec import BackEndKind, FrontEndKind, FusedLayerSpec
    from dsv41_kernels.moe.config import FP4MoEConfig
    from dsv41_kernels.moe.local_fp4 import _compile_local_fp4_dsl
    from dsv41_kernels.moe.mxfp8_linear import _compile_mxfp8_linear
    from dsv41_kernels.moe.prefill_cube import compile_grouped_fp4
    from dsv41_kernels.moe.prefill_vector import compile_prefill_vector
    from dsv41_kernels.spec_decode import draft_context, dspark_glue
    from dsv41_kernels.spec_decode.lmhead_mix import _compile_mix_dsl
    from dsv41_kernels.spec_decode.markov import _compile as _compile_markov
    from dsv41_kernels.spec_decode.rejection_sampler import _compile_opt65
    from dsv41_kernels.spec_decode.verify_dsl import compile_fused_verify, compile_resolve

    cases = {}
    for n in SUPPORTED_AIC:
        g = CoreGrid(n, 2 * n)
        for rows, aux, greedy in (
            (5, False, False),
            (6, False, False),
            (6, True, False),
            (6, False, True),
            (6, True, True),
        ):
            name = f"mix_t{rows}" + ("_aux" if aux else "") + ("_greedy" if greedy else "")
            cases[f"{name}_aic{n}"] = (_compile_mix_dsl.__wrapped__, (rows, aux, greedy, g), {})
        cases[f"prefill_cube_up_aic{n}"] = (compile_grouped_fp4.__wrapped__, (n, False), {})
        cases[f"prefill_cube_down_aic{n}"] = (compile_grouped_fp4.__wrapped__, (n, True), {})
        cases[f"prefill_vec_x_aic{n}"] = (compile_prefill_vector.__wrapped__, (2 * n, False), {})
        cases[f"prefill_vec_gate_aic{n}"] = (compile_prefill_vector.__wrapped__, (2 * n, True), {})
        cases[f"mxfp8_lin_15360_aic{n}"] = (_compile_mxfp8_linear.__wrapped__, (15360, g), {})
        cases[f"mxfp8_lin_5120_aic{n}"] = (_compile_mxfp8_linear.__wrapped__, (5120, g), {})
        cases[f"draft_fc_context_aic{n}"] = (draft_context._compile_fc_context.__wrapped__, (g,), {})
        cases[f"draft_m10_context_aic{n}"] = (draft_context._compile_m10_context.__wrapped__, (g,), {})
        cases[f"markov_local_i64_aic{n}"] = (_compile_markov.__wrapped__, (True, False, True, 8, g), {})
        cases[f"markov_local_i32_aic{n}"] = (_compile_markov.__wrapped__, (True, False, False, 8, g), {})
        cases[f"markov_sharded_i64_aic{n}"] = (_compile_markov.__wrapped__, (False, True, True, 8, g), {})
        cases[f"markov_sharded_i32_aic{n}"] = (_compile_markov.__wrapped__, (False, True, False, 8, g), {})
        cases[f"hc_gate_post_aic{n}"] = (compile_gate_hc.__wrapped__, (True, g), {})
        cases[f"hc_gate_nopost_aic{n}"] = (compile_gate_hc.__wrapped__, (False, g), {})
        cases[f"qli_cp8_c1_aic{n}"] = (compile_qli_cp8.__wrapped__, (6, 1024, 8192, 1028, torch.int64), {"ratio": 1, "candidate_source": True, "grid": g})
        cases[f"qli_cp8_c2_aic{n}"] = (compile_qli_cp8.__wrapped__, (6, 1024, 8192, 1028, torch.int64), {"ratio": 2, "candidate_source": False, "grid": g})
        cases[f"ubmem_large_ag_2d_b{2 * n}"] = (compile_large_all_gather_2d, (), {"strided": False, "poll_pause_cycles": 8, "blocks": 2 * n})
        cases[f"ubmem_r18_ag_2d_b{2 * n}"] = (compile_large_all_gather_2d, (), {"strided": True, "poll_pause_cycles": 8, "blocks": 2 * n})
        cases[f"ubmem_zb_ag_2d_b{2 * n}"] = (compile_zb_all_gather_2d, (), {"poll_pause_cycles": 8, "blocks": 2 * n})
        for draft in (False, True):
            cases[f"local_fp4_{'draft' if draft else 'target'}_aic{n}"] = (
                _compile_local_fp4_dsl,
                (FP4MoEConfig(pramp_mode=0),),
                {"draft": draft, "batched": True, "grid": g, "single_launch": True},
            )
        for idx64 in (False, True):
            for staged in (False, True):
                for tagged in (True, False):
                    t = f"verify_fused_{'i64' if idx64 else 'i32'}_{'staged' if staged else 'plain'}_{'tagged' if tagged else 'ring'}_aic{n}"
                    cases[t] = (compile_fused_verify.__wrapped__, (idx64, staged, tagged, 8, g), {})

    for s in (6, 32):
        cases[f"src_consumer_c1_s{s}_aic32"] = (
            compile_source_consumer.__wrapped__,
            (6, 1024, 69632, 256, torch.int64),
            {"ratio": 1, "prefix_stride": s, "score_ring_depth": 4, "grid": CoreGrid(32, 64)},
        )

    for spec, name in track_f_variants().items():
        cases[name] = (_compile_group_dsl.__wrapped__, (spec,), {})
        if not spec.inline_c1_consumer:
            for n in (28, 36):
                cases[f"{name}_aic{n}"] = (_compile_group_dsl.__wrapped__, (spec, CoreGrid(n, 2 * n)), {})

    for tag, fn in (
        ("engram_post_mx", engram_dsl._compile_engram_post_mx),
        ("engram_wkv", engram_dsl._compile_engram_wkv),
        ("engram_m10_quant", engram_dsl._compile_m10_quant),
        ("engram_m10_wkv_nd", engram_dsl._compile_m10_wkv_nd),
    ):
        cases[tag] = (fn.__wrapped__, (), {})

    for rows in (5, 6):
        cases[f"dspark_tail_post_t{rows}"] = (dspark_glue._compile_tail_post.__wrapped__, (rows,), {})
        cases[f"dspark_m9_tail_t{rows}"] = (dspark_glue._compile_m9_tail.__wrapped__, (rows,), {})

    cases["opt65_ag"] = (_compile_opt65.__wrapped__, (), {})
    cases["swa_ctx3_i64"] = (_compiled_ctx3_write.__wrapped__, (False,), {})
    cases["swa_ctx3_i32"] = (_compiled_ctx3_write.__wrapped__, (True,), {})
    cases["ubmem_all_reduce"] = (compile_all_reduce, (), {"poll_pause_cycles": 8})
    cases["ubmem_all_gather"] = (compile_all_gather, (), {"poll_pause_cycles": 8})
    base = TAGGED_GATHER_BASE
    for r0, c0 in ((6, 640), (6, 3200), (12, 768), (6, 768)):
        cases[f"ubmem_opt62_{r0}x{c0}"] = (compile_opt62, (r0, c0, base), {})
        base += 4096 + 2 * WORLD_SIZE * r0 * c0 * 4

    cases["hc_pre_t5"] = (compile_initial_hc_pre_norm.__wrapped__, (5, False, 0, False, 0, 0), {})
    cases["hc_pre_t6"] = (compile_initial_hc_pre_norm.__wrapped__, (6, False, 0, False, 0, 0), {})
    for wide in (False, True):
        sfx = "i64" if wide else "i32"
        cases[f"hc_boot_t6_m1_{sfx}"] = (compile_initial_hc_pre_norm.__wrapped__, (6, True, 1, wide, 0, 0), {})
        cases[f"hc_boot_t6_m3_{sfx}"] = (compile_initial_hc_pre_norm.__wrapped__, (6, True, 3, wide, 0, 0), {})
        cases[f"hc_boot_t5_m2_{sfx}"] = (compile_initial_hc_pre_norm.__wrapped__, (5, True, 2, wide, 0, 0), {})

    for tag, fe, swa, ps, mhc, c1 in (
        ("layer_l0_swa_bnd", "r21_mla", True, 6, -1, False),
        ("layer_l1_swa_s32", "r21_mla", True, 32, 2, False),
        ("layer_l1_swa_s6", "r21_mla", True, 6, 2, False),
        ("layer_mla_only_cont", "mla_only", False, 6, 2, False),
        ("layer_mla_only_bnd", "mla_only", False, 6, -1, False),
        ("layer_c1_short", "consumer_short", False, 6, 2, True),
    ):
        spec = FusedLayerSpec(
            6, FrontEndKind(fe), BackEndKind.W4A_N1_FULL, swa_only=swa, quant_mode=1,
            projection_stride=ps, w4b_mhc_mode=mhc, w4b_gsf_stride=6,
            consumer_pages=1 if c1 else 0, consumer_pitch=69632 if c1 else 0,
            consumer_capacity=1 if c1 else 0, consumer_dtype=torch.int64,
        )
        cases[tag] = (compile_fused_decode_layer.__wrapped__, (spec,), {})

    for s in (6, 32):
        cases[f"qkv_prelude_idx_s{s}"] = (compile_qkv_prelude, (6, s, False), {"indexed": True})
        cases[f"src_cache_c2_reidx_s{s}"] = (compile_source_cache.__wrapped__, (s, 64, False, 2, 128, False, False, (1024, 69632, 256, torch.int64), False), {})
        cases[f"src_cache_c2_plain_s{s}"] = (compile_source_cache.__wrapped__, (s, 64, False, 2, 128, False, False, None, False), {})
        cases[f"src_cache_c1_folded_s{s}"] = (compile_source_cache.__wrapped__, (s, 128, True, 1, 0, False, False, None, False), {})
        cases[f"src_l20_short_s{s}"] = (compile_l20_source.__wrapped__, (s, 128, True, False, False), {"ub_publish": True})

    cases["verify_resolve_t6"] = (compile_resolve.__wrapped__, (6, 8), {})
    return cases


def export(raw, out, *, reuse, only):
    import cannbotdsl as dsl
    from cannbotdsl.core.toolchain.ascendc import AscendCCompiler

    from dsv41_kernels._internal import ascendc as ascendc_mod

    cases = build_cases()

    def capture(self, c_code, *args, **kwargs):
        if self.npu_arch != "dav-3510" or self.barall or self.disable_function_merging:
            raise ValueError("Compiler flags differ from the standalone Makefile")
        raise Captured(c_code)

    raw.mkdir(exist_ok=True, parents=True)
    out.mkdir(exist_ok=True, parents=True)
    with patch.object(ascendc_mod, "_library", lambda: None):
        for tag in only or cases:
            build, args, kwargs = cases[tag]
            path = raw / f"{tag}.asc"
            with patch.object(dsl, "compile", lambda host, *specs, **kw: tensor_layouts(specs)):
                layouts = build(*args, **kwargs)
            if not reuse:
                with patch.object(AscendCCompiler, "compile_ascendc_to_so", capture):
                    try:
                        build(*args, **kwargs)
                    except Captured as result:
                        path.write_text(result.args[0], encoding="utf-8", newline="\n")
                    else:
                        raise RuntimeError(f"Missing fresh lowering for {tag}")
            code = standalone(path.read_text(encoding="utf-8"), tag, layouts)
            (out / path.name).write_text(code, encoding="utf-8", newline="\n")
            print(tag, len(code), flush=True)
    if not only:
        sources = ((out / f"{tag}.asc").read_text(encoding="utf-8") for tag in sorted(cases))
        (out.parent / "dsv41_ascendc_aot.h").write_text(public_header(sources), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("build/raw"))
    parser.add_argument("--out", type=Path, default=Path("generated"))
    parser.add_argument("--reuse", action="store_true", help="Reuse known matching raw exports")
    parser.add_argument("--only", nargs="+")
    options = parser.parse_args()
    with tempfile.TemporaryDirectory() as cache:
        os.environ["CANNBOTDSL_CACHE_DIR"] = cache
        export(options.raw, options.out, reuse=options.reuse, only=options.only)
