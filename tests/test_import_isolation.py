"""Fail closed on production sources, including lazy paths and nested kernels."""

import ast
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src/dsv41_kernels"
RUNTIME = frozenset({"torch", "torch_npu", "triton", "cannbotdsl", "dsv41_kernels"})
BAD_MEMBERS = {
    "getenv",
    "environ",
    "environb",
    "read_text",
    "exec_module",
    "TemporaryDirectory",
    "spec_from_file_location",
}
BAD_CALLS = {"exec", "eval", "compile", "__import__"}
RAW_FLAGS = {f"FLAG_{i}" for i in range(16)} | {"FLAG_IDS"}
LEGACY = ("_rsi_", "vllm_ascend_rsi_", "hotswap/", "dsv41_worker_ext", "rsi_ubmem_allreduce")


def crosses_boundary(path: str, module: str) -> bool:
    """Check model ownership for both package-qualified and relative names."""
    dependency = module.lstrip(".").removeprefix("dsv41_kernels.").partition(".")[0]
    if path.startswith("comm/"):
        return dependency in {"attention", "moe", "fused_layer"}
    return path == "attention/qsmla_n8.py" and dependency == "moe"


def audit(source: str, path: str = "module.py") -> list[str]:
    """Check the unexecuted code too, including aliased and delayed imports."""
    errors = []
    aliases = {}
    tree = ast.parse(source, filename=path)
    for marker in LEGACY:
        if marker in path.lower() or marker in source.lower():
            errors.append(f"{path}: legacy marker {marker!r}")
    for node in ast.walk(tree):

        def reject(reason: str, line: int = getattr(node, "lineno", 0)) -> None:
            errors.append(f"{path}:{line}: {reason}")

        if path != "_internal/sync_contract.py":
            if isinstance(node, ast.Name) and node.id in RAW_FLAGS:
                reject(f"raw hardware flag {node.id}")
            if isinstance(node, ast.Attribute) and node.attr in RAW_FLAGS:
                reject(f"raw hardware flag {node.attr}")
            if isinstance(node, ast.alias) and (node.name in RAW_FLAGS or node.asname in RAW_FLAGS):
                reject(f"raw hardware flag import {ast.unparse(node)}")
            if isinstance(node, ast.Constant) and node.value in RAW_FLAGS:
                reject(f"raw hardware flag lookup {node.value}")

        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for entry in node.names:
                if isinstance(node, ast.ImportFrom):
                    name = node.module or ""
                    if crosses_boundary(path, f"{name}.{entry.name}"):
                        reject(f"cross-layer import {name}.{entry.name}")
                    if node.level:
                        continue
                    aliases[entry.asname or entry.name] = entry.name
                    if entry.name in BAD_MEMBERS or (name == "os" and entry.name == "*"):
                        reject(entry.name)
                else:
                    name = entry.name
                    if crosses_boundary(path, name):
                        reject(f"cross-layer import {name}")
                root = name.partition(".")[0]
                if root not in RUNTIME and root not in sys.stdlib_module_names:
                    reject(f"external dependency {name}")
        if isinstance(node, ast.Attribute) and node.attr in BAD_MEMBERS:
            reject(node.attr)
        if (
            isinstance(node, ast.arg)
            and path == "attention/qsmla_n8.py"
            and node.arg in {"n1_bundle", "w4b_mhc_inputs"}
        ):
            reject(node.arg)
        if isinstance(node, ast.ExceptHandler) and len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
            reject("silent exception")
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        name = (
            fn.attr if isinstance(fn, ast.Attribute) else aliases.get(fn.id, fn.id) if isinstance(fn, ast.Name) else ""
        )
        if name in BAD_MEMBERS or name == "replace" or (name in BAD_CALLS and isinstance(fn, ast.Name)):
            reject(name)
        if (
            name == "getattr"
            and len(node.args) > 1
            and isinstance(node.args[1], ast.Constant)
            and node.args[1].value in BAD_MEMBERS
        ):
            reject(f"indirect {node.args[1].value}")
        if name == "import_module" and node.args:
            target = node.args[0]
            if isinstance(target, ast.Constant) and isinstance(target.value, str):
                if crosses_boundary(path, target.value):
                    reject(f"cross-layer import {target.value}")
                dep = target.value.partition(".")[0]
                if dep and dep not in RUNTIME and dep not in sys.stdlib_module_names:
                    reject(f"dynamic import {target.value}")
            elif not (
                path.split("/")[-1] == "__init__.py"
                and len(node.args) == 2
                and isinstance(node.args[1], ast.Name)
                and node.args[1].id == "__name__"
                and isinstance(target, ast.JoinedStr)
                and len(target.values) == 2
                and isinstance(target.values[0], ast.Constant)
                and target.values[0].value == "."
                and isinstance(target.values[1], ast.FormattedValue)
                and isinstance(target.values[1].value, ast.Name)
                and target.values[1].value.id in {"module", "name"}
            ):
                reject("nonliteral dynamic import")
        if name == "BlockSync" or "_sync_block_" in name:
            flags = [kw.value for kw in node.keywords if kw.arg == "flag_id"]
            if len(node.args) > 1:
                flags.append(node.args[1])
            for flag in flags:
                if isinstance(flag, (ast.Constant, ast.UnaryOp)):
                    reject(f"unregistered hardware flag {ast.unparse(flag)}")
    return errors


@pytest.mark.parametrize(
    ("path", "source"),
    [
        ("comm/ubmem_runtime.py", "from dsv41_kernels import attention"),
        ("comm/ubmem_runtime.py", "from ..moe.config import FP4MoEConfig"),
        ("comm/ubmem_dsl.py", "from importlib import import_module\nm=import_module('dsv41_kernels.moe')"),
        ("attention/qsmla_n8.py", "from ..moe import routing"),
        ("attention/qsmla_n8.py", "from .. import moe"),
    ],
)
def test_cross_layer_imports(path, source):
    assert audit(source, path)


def test_complete_distribution_boundary():
    errors = []
    for file in sorted(PACKAGE.rglob("*.py")):
        errors.extend(audit(file.read_text(encoding="utf-8"), file.relative_to(PACKAGE).as_posix()))
    assert not errors, "\n".join(errors)


def test_encoding_and_line_endings():
    files = [
        ROOT / "README.md",
        ROOT / "pyproject.toml",
        PACKAGE / "py.typed",
        *PACKAGE.rglob("*.py"),
        *(ROOT / "tests").rglob("*.py"),
    ]
    for path in files:
        raw = path.read_bytes()
        assert b"\r" not in raw and not raw.startswith(b"\xef\xbb\xbf"), path
        raw.decode("utf-8")


@pytest.mark.parametrize(
    "source",
    [
        "import vllm as core",
        "from vllm_ascend import envs",
        "def delayed():\n    from vllm.distributed import get_tp_group",
        "import os as o\nx=o.environ['X']",
        "from os import getenv as read",
        "getattr(os,'environ')",
        "from importlib import import_module as load\nload('vllm.v1')",
        "__import__('vllm')",
        "Path('k').read_text()",
        "source.replace('x','y')",
        "from tempfile import TemporaryDirectory",
        "loader.exec_module(m)",
        "a=BlockSync('mode',flag_id=3)",
        "vec_sync_block_wait(pipe,5,mode=0)",
        "from .._internal.sync_contract import FLAG_7 as ready",
        "barrier = sync_contract.FLAG_15",
        "barrier = FLAG_IDS[ti]",
        "barrier = getattr(sync_contract, 'FLAG_3')",
        "from ._rsi_legacy import compute",
        "x='VLLM_ASCEND_RSI_OPT41'",
        "import numpy",
    ],
)
def test_audit_negative_controls(source):
    assert audit(source)


def test_raw_hardware_flag_scope():
    for flag in range(16):
        source = f"ready = FLAG_{flag}"
        assert audit(source, "spec_decode/draft_context.py")
        assert not audit(source, "_internal/sync_contract.py")
    assert not audit("ready = DRAFT_CTX_FC_DONE")


def test_clean_import_in_fresh_interpreter():
    script = f"""
import sys
sys.path.insert(0,{str(PACKAGE.parent)!r})
import dsv41_kernels as k
for name in ('comm','engram','spec_decode','moe','attention','fused_layer'):
    assert getattr(k,name).__name__ == 'dsv41_kernels.'+name
assert not any(m.split('.')[0] in ('vllm','vllm_ascend','torch','torch_npu','triton','cannbotdsl') for m in sys.modules)
assert not k.check_compatibility().eligible_950dt_tp8
"""
    subprocess.run([sys.executable, "-I", "-S", "-B", "-c", script], check=True)


@pytest.mark.parametrize("package", ["comm", "attention", "moe", "fused_layer", "engram", "spec_decode"])
def test_public_tensor_bindings_exist(package):
    """Lazy package exports must name real definitions in shipped Python files."""
    directory = PACKAGE / package
    module = ast.parse((directory / "__init__.py").read_text(encoding="utf-8"))
    bindings = {}
    definitions = {}
    for node in ast.walk(module):
        if not isinstance(node, ast.ImportFrom) or node.level != 1:
            continue
        if node.module not in definitions:
            source = ast.parse((directory / f"{node.module}.py").read_text(encoding="utf-8"))
            declared = set()
            for item in source.body:
                if isinstance(item, (ast.FunctionDef, ast.ClassDef)):
                    declared.add(item.name)
                elif isinstance(item, ast.Assign) and isinstance(item.value, ast.Name) and item.value.id in declared:
                    declared.update(target.id for target in item.targets if isinstance(target, ast.Name))
            definitions[node.module] = declared
        for entry in node.names:
            assert entry.name in definitions[node.module], (package, node.module, entry.name)
            bindings[entry.asname or entry.name] = node.module
    public = getattr(__import__("dsv41_kernels"), package)
    assert bindings and set(bindings) == set(public.__all__)
    if "_EXPORTS" in vars(public):
        assert bindings == public._EXPORTS


def test_attention_delivery_imports_without_cannbotdsl():
    """PR 4 and 5 can resolve the public bindings without loading the native compiler."""
    script = f"""
import sys
from types import ModuleType

sys.path.insert(0, {str(PACKAGE.parent)!r})
sys.modules["cannbotdsl"] = None
torch = ModuleType("torch")
torch.Tensor = type("Tensor", (), {{}})
torch.device = type("device", (), {{}})
torch.dtype = type("dtype", (), {{}})
sys.modules["torch"] = torch
triton = ModuleType("triton")
triton.__path__ = []
triton.jit = lambda fn: fn
sys.modules["triton"] = triton
language = ModuleType("triton.language")
language.constexpr = object()
sys.modules["triton.language"] = language

from dsv41_kernels import attention
from dsv41_kernels.attention import c2_compress, decode_plan, qsmla_n8, source_consumer

for name, module in {{
    "allocate_fused_mla_workspace": qsmla_n8,
    "copy_draft_plan": decode_plan,
    "copy_qli_plan": decode_plan,
    "copy_qli_plan_pair": decode_plan,
    "project_t6": c2_compress,
    "run_qkv_source_consumer": source_consumer,
    "supports_source_consumer": source_consumer,
}}.items():
    assert name in attention.__all__
    assert getattr(attention, name) is getattr(module, name)
assert c2_compress._compile.cache_info().currsize == 0
assert source_consumer._write_short_indices_body.cache_info().currsize == 0
assert "dsv41_kernels.attention.qkv_prelude" not in sys.modules
assert "dsv41_kernels.attention.qsmla_n8_dsl" not in sys.modules
"""
    subprocess.run([sys.executable, "-I", "-S", "-B", "-c", script], check=True)
