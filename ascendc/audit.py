"""Inventory Python kernel launches, scheduling sites and actual AscendC grids without importing torch."""

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "dsv41_kernels"
SITES = re.compile(
    r"\b(?:get_(?:block_idx|subblock_id|stream_limit|device_properties|platform_info)|"
    r"global_sync_all|cube_sync_all|vec_sync_all|BlockSync|stream_grid|prepare_launch|"
    r"(?:cube|vec)_sync_block_(?:arrive|wait))\b"
    r"|\b(?:NUM_CORES|AI[CV]_CORE_MAX_NUM|NUM_BLOCKS|AIV_BLOCKS|LARGE_AG_AIV_BLOCKS|num_ai[cv]|resident_aic)\s*="
    r"|\b(?:core|aiv|worker|owner|bid|block|cube_core_num|vector_core_num|target_aiv)\s*"
    r"(?:[<>!=]=?|[*/%+-])\s*(?:2[789]|3[0126]|5[6-9]|6[0-4]|72)\b"
)
DEVICE_SITES = re.compile(
    r"\b(?:block_idx|block_num|asc_get_sub_block_(?:id|num)|ffts_cross_core_sync|"
    r"asc_sync_block_wait|asc_sync_wait|asc_sync_notify|asc_sync_data_barrier)\b"
)


def inventory():
    for path in sorted(SOURCE.rglob("*.py")):
        rel = path.relative_to(ROOT).as_posix()
        source = path.read_text(encoding="utf-8-sig")
        for node in sorted(ast.walk(ast.parse(source)), key=lambda n: getattr(n, "lineno", 0)):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Subscript):
                name = ast.unparse(node.func.value)
                if name == "programs":  # dictionary lookup for the precompiled OPT-62 program
                    continue
                kind = "Triton" if isinstance(node.func.slice, ast.Tuple) else "DSL"
                yield kind, rel, node.lineno, ast.unparse(node.func)
        for line, body in enumerate(source.splitlines(), 1):
            if SITES.search(body) and not body.lstrip().startswith("#"):
                yield "site", rel, line, body.strip()
    for path in sorted((ROOT / "ascendc" / "generated").glob("*.asc")):
        code = path.read_text(encoding="utf-8")
        (launch,) = re.finditer(r"(dsv41_\w+_aic(\d+)_v1_kernel)<<<(\d+),", code)
        if launch[2] != launch[3] or code.count("<<<") != 1:
            raise ValueError(f"Unexpected launch in {path}")
        line = code.count("\n", 0, launch.start()) + 1
        yield "AOT", path.relative_to(ROOT).as_posix(), line, f"{launch[1]}[{launch[3]}]"
        for line, body in enumerate(code.splitlines(), 1):
            if DEVICE_SITES.search(body) and not body.lstrip().startswith("//"):
                yield "device", path.relative_to(ROOT).as_posix(), line, body.strip()


if __name__ == "__main__":
    for kind, path, line, expression in inventory():
        print(f"{kind}\t{path}:{line}\t{expression}")
