"""Offline only. Rebuild the checked-in AscendC units from the DSL specifications."""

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


def export(raw, out, *, reuse, only):
    import cannbotdsl as dsl
    from cannbotdsl.core.toolchain.ascendc import AscendCCompiler

    from dsv41_kernels._internal.core_grid import SUPPORTED_AIC, CoreGrid
    from dsv41_kernels.fused_layer.group_compose import _compile_group_dsl, track_f_variants
    from dsv41_kernels.spec_decode.lmhead_mix import _compile_mix_dsl

    cases = {}
    for n in SUPPORTED_AIC:
        for rows, aux, greedy in (
            (5, False, False),
            (6, False, False),
            (6, True, False),
            (6, False, True),
            (6, True, True),
        ):
            name = f"mix_t{rows}" + ("_aux" if aux else "") + ("_greedy" if greedy else "")
            cases[f"{name}_aic{n}"] = (_compile_mix_dsl.__wrapped__, (rows, aux, greedy, CoreGrid(n, 2 * n)))
    for spec, name in track_f_variants().items():
        for n in SUPPORTED_AIC:
            tag = name if n == 32 else f"{name}_aic{n}"
            cases[tag] = (_compile_group_dsl.__wrapped__, (spec, CoreGrid(n, 2 * n)))

    def capture(self, c_code, *args, **kwargs):
        if self.npu_arch != "dav-3510" or self.barall or self.disable_function_merging:
            raise ValueError("Compiler flags differ from the standalone Makefile")
        raise Captured(c_code)

    raw.mkdir(exist_ok=True, parents=True)
    out.mkdir(exist_ok=True, parents=True)
    # The tuned 32-core group units are maintained in AscendC. A generic
    # lowering is useful for comparison but regresses the production path.
    pinned = set(track_f_variants().values())
    for tag in only or cases:
        if not only and tag in pinned:
            src = Path(__file__).resolve().parent / "generated" / f"{tag}.asc"
            target = out / src.name
            if target.resolve() != src:
                target.write_bytes(src.read_bytes())
            print(tag, "preserved AscendC specialization", flush=True)
            continue
        build, args = cases[tag]
        path = raw / f"{tag}.asc"
        with patch.object(dsl, "compile", lambda host, *specs: tensor_layouts(specs)):
            layouts = build(*args)
        if not reuse:
            with patch.object(AscendCCompiler, "compile_ascendc_to_so", capture):
                try:
                    build(*args)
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
    parser.add_argument(
        "--only", nargs="+", help="Explicitly lower these units, even pinned Track F 32 specializations"
    )
    options = parser.parse_args()
    with tempfile.TemporaryDirectory() as cache:
        os.environ["CANNBOTDSL_CACHE_DIR"] = cache
        export(options.raw, options.out, reuse=options.reuse, only=options.only)
