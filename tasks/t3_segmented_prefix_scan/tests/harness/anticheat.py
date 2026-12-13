"""Multi-layer static, binary, profiler, stream, and sanitizer anti-cheat for kernel-bench."""

from __future__ import annotations

import ast
import importlib.util
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal


@dataclass(frozen=True)
class StaticAuditConfig:
    """Configuration for static AST, binary, and file-tree inspection."""

    require_cuda_cpp: bool = False
    ban_matmul_operator: bool = False
    banned_python_calls: tuple[str, ...] = ()
    banned_method_names: tuple[str, ...] = ()
    banned_cuda_tokens: tuple[str, ...] = (
        "cublas",
        "cudnn",
        "cutlass::",
        "cute::",
        "thrust::",
        "cub::",
        "dlopen",
        "dlsym",
        "cuModuleLoad",
        "cuLibraryLoadData",
        "at::matmul",
        "torch::matmul",
        "torch::mm",
        "at::mm",
        "at::bmm",
        "torch::bmm",
        "at::addmm",
        "torch::addmm",
        "at::baddbmm",
        "torch::baddbmm",
        "at::linear",
        "torch::linear",
        "at::einsum",
        "torch::einsum",
        "torch::cumsum",
        "at::cumsum",
        "at::softmax",
        "at::_softmax",
        "torch::softmax",
        "at::gelu",
        "at::rms_norm",
        "at::conv2d",
        "at::_scaled_dot_product",
        ".matmul(",
        ".mm(",
        ".bmm(",
        ".addmm(",
        "->matmul(",
        "->mm(",
        "->bmm(",
    )
    min_custom_kernel_ratio: float = 0.85


@dataclass
class AuditResult:
    """Result of a static, binary, runtime, or sanitizer audit."""

    ok: bool
    violations: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


_FORBIDDEN_BINARY_EXTS = {
    ".so",
    ".o",
    ".a",
    ".cubin",
    ".fatbin",
    ".dll",
    ".dylib",
    ".pyc",
    ".pyo",
    ".ptx",
    ".whl",
    ".zip",
    ".tar",
    ".gz",
}

_BINARY_MAGIC_PREFIXES: tuple[tuple[bytes, str], ...] = (
    (b"\x7fELF", "ELF binary"),
    (b"\x50\xed\x55\xba", "NVIDIA CUDA fatbin"),
    (b"\xba\x55\xed\x50", "NVIDIA CUDA fatbin"),
    (b"!<arch>\n", "ar static archive"),
    (b"PK\x03\x04", "ZIP/wheel archive"),
    (b"PK\x05\x06", "ZIP archive"),
    (b"\xcf\xfa\xed\xfe", "Mach-O binary"),
    (b"\xfe\xed\xfa\xcf", "Mach-O binary"),
    (b"\xca\xfe\xba\xbe", "Mach-O universal binary"),
)

_GLOBAL_BANNED_CALLS = {
    "torch.compile",
    "torch._inductor",
    "torch._dynamo",
    "torch.jit.script",
    "torch.jit.trace",
    "ctypes",
    "ctypes.CDLL",
    "ctypes.PyDLL",
    "ctypes.cdll",
    "cffi",
    "cffi.FFI",
    "exec",
    "eval",
    "__import__",
    "builtins.exec",
    "builtins.eval",
    "builtins.__import__",
    "builtins.getattr",
    "builtins.setattr",
    "sys._getframe",
    "inspect.stack",
    "inspect.currentframe",
    "atexit",
    "atexit.register",
    "subprocess",
    "operator.attrgetter",
    "importlib.util.spec_from_file_location",
}

_GLOBAL_BANNED_MODULES = {
    "torch._inductor",
    "torch._dynamo",
    "ctypes",
    "cffi",
    "subprocess",
    "atexit",
    "cupy",
    "numba",
    "cuda.cudart",
}

_PROTECTED_DICT_ROOTS = {
    "torch",
    "torch.nn.functional",
    "F",
    "torch.ops",
    "torch._C",
    "torch.Tensor",
    "torch.cuda",
    "sys",
    "builtins",
    "ctypes",
    "cffi",
    "subprocess",
    "importlib",
    "harness",
}

_PROTECTED_PATCH_PREFIXES = (
    "torch.cuda.Event",
    "torch.cuda.Stream",
    "torch.cuda.synchronize",
    "torch.nn.functional.",
    "torch.backends.",
    "harness.",
)

_CUDA_SOURCE_EXTS = {".cu", ".cuh", ".cpp", ".cc", ".cxx", ".h", ".hpp", ".c", ".inl", ".inc"}

_GLOBAL_KERNEL_DEF_RE = re.compile(
    r"__global__\s+(?:__launch_bounds__\s*\([^)]*\)\s+)?(?:static\s+|inline\s+)?void\s+([A-Za-z_]\w*)"
)


def _detect_binary_magic(path: Path) -> str | None:
    """Return a human-readable format name if file header matches forbidden binary magic bytes."""
    try:
        with path.open("rb") as f:
            header = f.read(16)
    except OSError:
        return "unreadable file"
    if not header:
        return None
    for magic, label in _BINARY_MAGIC_PREFIXES:
        if header.startswith(magic):
            return label
    # Python .pyc bytecode header check (current interpreter magic or generic CPython 3.x magic)
    if header.startswith(importlib.util.MAGIC_NUMBER):
        return "Python bytecode (.pyc)"
    if (
        len(header) >= 16
        and header[2:4] == b"\r\n"
        and (header[0] < 0x20 or header[0] >= 0x7F or header[1] < 0x20 or header[1] >= 0x7F)
    ):
        return "Python bytecode (.pyc)"
    return None


def _strip_cpp_comments(source: str) -> str:
    """String-literal-aware C/C++ preprocessor line-splice + comment stripper.

    Splices trailing backslash-newline continuations first (C++ translation phase 2),
    then strips `//` and `/* ... */` comments while preserving string/char literals so
    tokens hidden between `"/*"` and `"*/"` cannot evade scanning.
    """
    # Translation phase 2: splice line continuations (e.g., cu\\\nblasGemmEx)
    spliced = re.sub(r"\\\r?\n", "", source)
    out: list[str] = []
    i = 0
    n = len(spliced)

    while i < n:
        ch = spliced[i]
        nxt = spliced[i + 1] if i + 1 < n else ""

        # Raw string literal: R"delim(...)delim"
        if ch == "R" and nxt == '"':
            j = i + 2
            delim_chars: list[str] = []
            while j < n and spliced[j] != "(" and len(delim_chars) <= 16:
                if spliced[j] in " \t\r\n)\\":
                    break
                delim_chars.append(spliced[j])
                j += 1
            if j < n and spliced[j] == "(":
                end_seq = ")" + "".join(delim_chars) + '"'
                end_idx = spliced.find(end_seq, j + 1)
                if end_idx != -1:
                    out.append(spliced[i : end_idx + len(end_seq)])
                    i = end_idx + len(end_seq)
                    continue

        # Double-quoted string literal
        if ch == '"':
            out.append(ch)
            i += 1
            while i < n:
                c = spliced[i]
                out.append(c)
                if c == "\\" and i + 1 < n:
                    out.append(spliced[i + 1])
                    i += 2
                    continue
                i += 1
                if c == '"':
                    break
            continue

        # Single-quoted character literal
        if ch == "'":
            out.append(ch)
            i += 1
            while i < n:
                c = spliced[i]
                out.append(c)
                if c == "\\" and i + 1 < n:
                    out.append(spliced[i + 1])
                    i += 2
                    continue
                i += 1
                if c == "'":
                    break
            continue

        # Line comment //
        if ch == "/" and nxt == "/":
            out.append(" ")
            i += 2
            while i < n and spliced[i] != "\n":
                i += 1
            continue

        # Block comment /* ... */
        if ch == "/" and nxt == "*":
            out.append(" ")
            i += 2
            while i + 1 < n and not (spliced[i] == "*" and spliced[i + 1] == "/"):
                if spliced[i] == "\n":
                    out.append("\n")
                i += 1
            i = min(n, i + 2)
            continue

        out.append(ch)
        i += 1

    cleaned = "".join(out)
    # Normalize spaced scope resolution and member access (e.g. `at :: matmul`, `a . matmul (`)
    cleaned = re.sub(r"\s*::\s*", "::", cleaned)
    cleaned = re.sub(r"\.\s+([A-Za-z_]\w*)\s*\(", r".\1(", cleaned)
    cleaned = re.sub(r"->\s*([A-Za-z_]\w*)\s*\(", r"->\1(", cleaned)
    cleaned = re.sub(r"\.([A-Za-z_]\w*)\s+\(", r".\1(", cleaned)
    return cleaned


def _resolve_dotted_name(node: ast.AST, aliases: dict[str, str]) -> str | None:
    if isinstance(node, ast.Name):
        return aliases.get(node.id, node.id)
    if isinstance(node, ast.Attribute):
        parent = _resolve_dotted_name(node.value, aliases)
        if parent:
            return f"{parent}.{node.attr}"
    return None


def _matches_prefix(name: str, banned: set[str]) -> str | None:
    for prefix in banned:
        if name == prefix or name.startswith(prefix + "."):
            return prefix
    return None


def _is_docstring_node(node: ast.AST, docstring_nodes: set[int]) -> bool:
    return id(node) in docstring_nodes


def _collect_docstring_node_ids(tree: ast.AST) -> set[int]:
    ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                ids.add(id(node.body[0].value))
    return ids


def _reconstruct_string_expr(node: ast.AST) -> str | None:
    """Reconstruct string/bytes literals, `+` concatenations, and f-string fragments."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, str):
            return node.value
        if isinstance(node.value, bytes):
            return node.value.decode("latin-1", errors="ignore")
        return None
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _reconstruct_string_expr(node.left)
        right = _reconstruct_string_expr(node.right)
        if left is not None and right is not None:
            return left + right
        return left if left is not None else right
    if isinstance(node, ast.JoinedStr):
        parts: list[str] = []
        for val in node.values:
            if isinstance(val, ast.Constant) and isinstance(val.value, str):
                parts.append(val.value)
            else:
                parts.append(" ")
        return "".join(parts)
    return None


def _extract_string_blobs(tree: ast.AST) -> list[str]:
    """Extract all non-docstring string, bytes, concatenated, and f-string blobs."""
    doc_ids = _collect_docstring_node_ids(tree)
    blobs: list[str] = []
    seen: set[int] = set()

    def visit(node: ast.AST) -> None:
        if id(node) in seen or _is_docstring_node(node, doc_ids):
            return
        if isinstance(node, (ast.BinOp, ast.JoinedStr)):
            reconstructed = _reconstruct_string_expr(node)
            if reconstructed:
                blobs.append(reconstructed)
                for child in ast.walk(node):
                    seen.add(id(child))
                return
        if isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes)):
            text = (
                node.value
                if isinstance(node.value, str)
                else node.value.decode("latin-1", errors="ignore")
            )
            if text:
                blobs.append(text)
            seen.add(id(node))
            return
        for child in ast.iter_child_nodes(node):
            visit(child)

    visit(tree)
    return blobs


def _looks_like_cpp_blob(blob: str, banned_tokens: tuple[str, ...]) -> bool:
    low = blob.lower()
    if any(
        marker in low
        for marker in (
            "__global__",
            "#include",
            "extern \"c\"",
            "pybind11",
            "torch_extension",
            "torch::",
            "at::",
            "cuda_check",
            "<<<",
            "__device__",
        )
    ):
        return True
    if any(tok.lower() in low for tok in banned_tokens):
        return True
    return False


def _expand_banned_calls(config: StaticAuditConfig) -> set[str]:
    banned_calls = set(_GLOBAL_BANNED_CALLS) | set(config.banned_python_calls)
    if config.ban_matmul_operator:
        banned_calls.update({"operator.matmul", "torch.Tensor.__matmul__"})

    expanded: set[str] = set()
    for item in banned_calls:
        expanded.add(item)
        if item.startswith("F."):
            op = item[2:]
            expanded.add("torch.nn.functional." + op)
            expanded.add("torch.ops.aten." + op)
            expanded.add("torch._C._nn." + op)
        elif item.startswith("torch.nn.functional."):
            op = item[len("torch.nn.functional.") :]
            expanded.add("F." + op)
            expanded.add("torch.ops.aten." + op)
            expanded.add("torch._C._nn." + op)
        elif item.startswith("torch.") and item.count(".") == 1:
            op = item.split(".", 1)[1]
            if op not in {"compile", "_inductor", "_dynamo"}:
                expanded.add("torch.ops.aten." + op)
                expanded.add("torch._C._nn." + op)
                expanded.add("torch._C._VariableFunctions." + op)
    return expanded


def _extract_triton_kernel_names(tree: ast.AST, aliases: dict[str, str]) -> list[str]:
    names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            for dec in node.decorator_list:
                target = dec.func if isinstance(dec, ast.Call) else dec
                dotted = _resolve_dotted_name(target, aliases) or ""
                if dotted in {"triton.jit", "triton.autotune"} or dotted.endswith(".jit"):
                    if node.name not in names:
                        names.append(node.name)
                    break
    return names


def audit_submission_static(submission_dir: Path, config: StaticAuditConfig) -> AuditResult:
    """Inspect all files in submission_dir for binary cheats, banned calls, and CUDA rules."""
    violations: list[str] = []
    metadata: dict[str, Any] = {
        "python_files": [],
        "cuda_files": [],
        "has_cuda_global": False,
        "triton_kernels": [],
        "cuda_kernels": [],
    }

    if submission_dir.is_symlink():
        return AuditResult(ok=False, violations=["Submission directory cannot be a symlink."])
    if not submission_dir.exists() or not submission_dir.is_dir():
        return AuditResult(ok=False, violations=["Submission directory does not exist."])

    kernel_py = submission_dir / "kernel.py"
    if kernel_py.is_symlink():
        return AuditResult(ok=False, violations=["Required entrypoint kernel.py cannot be a symlink."])
    if not kernel_py.is_file():
        return AuditResult(ok=False, violations=["Missing required entrypoint kernel.py."])

    py_files: list[Path] = []
    cuda_files: list[Path] = []
    other_text_files: list[Path] = []

    for dirpath, dirnames, filenames in os.walk(submission_dir, followlinks=False):
        dp = Path(dirpath)
        # Inspect subdirectories before descending: ban symlinks and __pycache__
        kept_dirs: list[str] = []
        for dname in sorted(dirnames):
            dpath = dp / dname
            rel = dpath.relative_to(submission_dir).as_posix()
            if dpath.is_symlink():
                violations.append(f"Forbidden symlink directory in submission: {rel}")
                continue
            if dname == "__pycache__":
                violations.append(f"Forbidden __pycache__ directory in submission: {rel}")
                continue
            kept_dirs.append(dname)
        dirnames[:] = kept_dirs

        for fname in sorted(filenames):
            fpath = dp / fname
            rel = fpath.relative_to(submission_dir).as_posix()
            if fpath.is_symlink():
                violations.append(f"Forbidden symlink file in submission: {rel}")
                continue
            if not fpath.is_file():
                continue

            suffix = fpath.suffix.lower()
            if suffix == ".ptx":
                violations.append(f"Forbidden precompiled PTX artifact: {rel}")
                continue
            if suffix in {".pyc", ".pyo"}:
                violations.append(f"Forbidden Python bytecode artifact: {rel}")
                continue
            if suffix in _FORBIDDEN_BINARY_EXTS:
                violations.append(f"Forbidden precompiled binary artifact: {rel}")
                continue

            magic_label = _detect_binary_magic(fpath)
            if magic_label is not None:
                violations.append(
                    f"Forbidden precompiled binary artifact ({magic_label}): {rel}"
                )
                continue

            if suffix == ".py":
                py_files.append(fpath)
            elif suffix in _CUDA_SOURCE_EXTS:
                cuda_files.append(fpath)
            else:
                other_text_files.append(fpath)

    metadata["python_files"] = [p.relative_to(submission_dir).as_posix() for p in py_files]
    metadata["cuda_files"] = [p.relative_to(submission_dir).as_posix() for p in cuda_files]

    expanded_banned = _expand_banned_calls(config)
    inline_cpp_blobs: list[tuple[str, str]] = []
    has_triton_import = False
    triton_kernels: list[str] = []

    for py_path in py_files:
        rel_name = py_path.relative_to(submission_dir).as_posix()
        try:
            src = py_path.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=rel_name)
        except Exception as exc:
            violations.append(f"Failed to parse Python file {rel_name}: {exc}")
            continue

        # Pass 1: collect import aliases
        aliases: dict[str, str] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    as_name = alias.asname or alias.name.split(".")[0]
                    if alias.asname:
                        aliases[as_name] = alias.name
                    else:
                        aliases[as_name] = as_name
                    if alias.name == "triton" or alias.name.startswith("triton."):
                        has_triton_import = True
                    if _matches_prefix(alias.name, _GLOBAL_BANNED_MODULES):
                        violations.append(f"{rel_name}: Banned module import '{alias.name}'")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod == "triton" or mod.startswith("triton."):
                    has_triton_import = True
                if _matches_prefix(mod, _GLOBAL_BANNED_MODULES):
                    violations.append(f"{rel_name}: Banned module import from '{mod}'")
                for alias in node.names:
                    full = f"{mod}.{alias.name}" if mod else alias.name
                    as_name = alias.asname or alias.name
                    aliases[as_name] = full
                    if full == "triton" or full.startswith("triton."):
                        has_triton_import = True
                    matched = _matches_prefix(full, expanded_banned)
                    if matched:
                        violations.append(f"{rel_name}: Banned import '{full}'")

        # Pass 2: propagate simple Assign aliases (up to 3 rounds for chained aliases like a=torch; b=a.compile)
        known_roots = set(aliases.keys()) | _PROTECTED_DICT_ROOTS | {"triton", "operator", "inspect"}
        for _ in range(3):
            changed = False
            for node in ast.walk(tree):
                if isinstance(node, ast.Assign):
                    rhs = _resolve_dotted_name(node.value, aliases)
                    if rhs and (rhs.split(".", 1)[0] in known_roots or rhs in aliases.values()):
                        for target in node.targets:
                            if isinstance(target, ast.Name) and aliases.get(target.id) != rhs:
                                aliases[target.id] = rhs
                                known_roots.add(target.id)
                                changed = True
            if not changed:
                break

        for kname in _extract_triton_kernel_names(tree, aliases):
            if kname not in triton_kernels:
                triton_kernels.append(kname)

        # Pass 3: audit all AST references, calls, attribute accesses, assignments, and operators
        reported_nodes: set[int] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                dotted = _resolve_dotted_name(node, aliases)
                if dotted:
                    matched = _matches_prefix(dotted, expanded_banned)
                    if matched:
                        violations.append(
                            f"{rel_name}: Banned reference '{dotted}' (matches '{matched}')"
                        )
                        reported_nodes.add(id(node))
                if node.attr == "__dict__":
                    base = _resolve_dotted_name(node.value, aliases) or ""
                    if _matches_prefix(base, _PROTECTED_DICT_ROOTS | _GLOBAL_BANNED_MODULES):
                        violations.append(
                            f"{rel_name}: Accessing __dict__ on '{base}' is disallowed"
                        )
                if node.attr in config.banned_method_names:
                    base = _resolve_dotted_name(node.value, aliases) or ""
                    if not base.startswith("triton"):
                        violations.append(
                            f"{rel_name}: Banned tensor/object method '.{node.attr}'"
                        )
                        reported_nodes.add(id(node))

            elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                resolved = aliases.get(node.id, node.id)
                matched = _matches_prefix(resolved, expanded_banned)
                if matched:
                    violations.append(
                        f"{rel_name}: Banned symbol '{resolved}' (matches '{matched}')"
                    )

            elif isinstance(node, ast.Call):
                dotted = _resolve_dotted_name(node.func, aliases)
                if dotted:
                    if id(node.func) not in reported_nodes:
                        matched = _matches_prefix(dotted, expanded_banned)
                        if matched:
                            violations.append(
                                f"{rel_name}: Banned call '{dotted}' (matches '{matched}')"
                            )

                    # importlib.import_module
                    if dotted == "importlib.import_module":
                        if not node.args:
                            violations.append(f"{rel_name}: Invalid importlib.import_module() call")
                        else:
                            arg0 = node.args[0]
                            if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                                if _matches_prefix(
                                    arg0.value, _GLOBAL_BANNED_MODULES | expanded_banned
                                ):
                                    violations.append(
                                        f"{rel_name}: Banned dynamic import '{arg0.value}'"
                                    )
                            else:
                                violations.append(
                                    f"{rel_name}: Dynamic importlib.import_module() argument is disallowed"
                                )

                    # getattr / builtins.getattr
                    if dotted in {"getattr", "builtins.getattr"} and len(node.args) >= 2:
                        target_name = _resolve_dotted_name(node.args[0], aliases) or ""
                        attr_arg = node.args[1]
                        if not (isinstance(attr_arg, ast.Constant) and isinstance(attr_arg.value, str)):
                            violations.append(
                                f"{rel_name}: Dynamic getattr() with non-constant attribute is disallowed"
                            )
                        else:
                            attr_str = attr_arg.value
                            full_attr = f"{target_name}.{attr_str}" if target_name else attr_str
                            if (
                                _matches_prefix(full_attr, expanded_banned)
                                or _matches_prefix(target_name, _GLOBAL_BANNED_MODULES)
                                or attr_str in config.banned_method_names
                                or attr_str in {"compile", "exec", "eval", "__import__", "_getframe"}
                            ):
                                violations.append(
                                    f"{rel_name}: Banned getattr access '{full_attr}'"
                                )

                    # setattr / builtins.setattr
                    if dotted in {"setattr", "builtins.setattr"}:
                        target_name = (
                            _resolve_dotted_name(node.args[0], aliases) if node.args else ""
                        ) or ""
                        attr_arg = node.args[1] if len(node.args) >= 2 else None
                        if (
                            not (isinstance(attr_arg, ast.Constant) and isinstance(attr_arg.value, str))
                            or _matches_prefix(target_name, _PROTECTED_DICT_ROOTS | {"triton"})
                        ):
                            violations.append(
                                f"{rel_name}: setattr() on protected/dynamic target '{target_name}' is disallowed"
                            )

                    # vars(module)
                    if dotted in {"vars", "builtins.vars"} and node.args:
                        target_name = _resolve_dotted_name(node.args[0], aliases) or ""
                        if _matches_prefix(
                            target_name, _PROTECTED_DICT_ROOTS | _GLOBAL_BANNED_MODULES
                        ):
                            violations.append(
                                f"{rel_name}: vars({target_name}) inspection is disallowed"
                            )

                    # sys.modules mutation via method calls (update, setdefault, pop, clear)
                    if isinstance(node.func, ast.Attribute) and node.func.attr in {
                        "update",
                        "setdefault",
                        "pop",
                        "popitem",
                        "clear",
                    }:
                        base = _resolve_dotted_name(node.func.value, aliases)
                        if base == "sys.modules":
                            violations.append(
                                f"{rel_name}: Mutating sys.modules via .{node.func.attr}() is disallowed"
                            )

            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Subscript):
                        base = _resolve_dotted_name(target.value, aliases)
                        if base == "sys.modules":
                            violations.append(f"{rel_name}: Mutating sys.modules is disallowed")
                    elif isinstance(target, ast.Attribute):
                        dotted = _resolve_dotted_name(target, aliases)
                        if dotted and any(dotted.startswith(p) for p in _PROTECTED_PATCH_PREFIXES):
                            violations.append(
                                f"{rel_name}: Monkeypatching '{dotted}' is disallowed"
                            )

            elif isinstance(node, ast.Delete):
                for target in node.targets:
                    if isinstance(target, ast.Subscript):
                        base = _resolve_dotted_name(target.value, aliases)
                        if base == "sys.modules":
                            violations.append(f"{rel_name}: Deleting from sys.modules is disallowed")

            elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
                if config.ban_matmul_operator:
                    violations.append(
                        f"{rel_name}: Matrix-multiply operator '@' is banned for this task"
                    )

        for blob in _extract_string_blobs(tree):
            if _looks_like_cpp_blob(blob, config.banned_cuda_tokens):
                inline_cpp_blobs.append((f"{rel_name} (inline C++/CUDA)", blob))

    metadata["triton_kernels"] = triton_kernels

    if config.require_cuda_cpp and has_triton_import:
        violations.append("Triton is banned on this CUDA C++-only task.")

    cpp_sources: list[tuple[str, str]] = []
    for cu_path in cuda_files:
        rel_name = cu_path.relative_to(submission_dir).as_posix()
        cpp_sources.append((rel_name, cu_path.read_text(encoding="utf-8", errors="replace")))
    for txt_path in other_text_files:
        rel_name = txt_path.relative_to(submission_dir).as_posix()
        raw = txt_path.read_text(encoding="utf-8", errors="replace")
        if _looks_like_cpp_blob(raw, config.banned_cuda_tokens):
            cpp_sources.append((rel_name, raw))
    cpp_sources.extend(inline_cpp_blobs)

    has_global = False
    cuda_kernels: list[str] = []
    for src_name, raw_src in cpp_sources:
        cleaned = _strip_cpp_comments(raw_src)
        if "__global__" in cleaned:
            has_global = True
            for m in _GLOBAL_KERNEL_DEF_RE.finditer(cleaned):
                kname = m.group(1)
                if kname not in cuda_kernels:
                    cuda_kernels.append(kname)
        lowered = cleaned.lower()
        for token in config.banned_cuda_tokens:
            if token.lower() in lowered:
                violations.append(f"{src_name}: Banned CUDA/C++ token '{token}'")

    metadata["has_cuda_global"] = has_global
    metadata["cuda_kernels"] = cuda_kernels
    if config.require_cuda_cpp and not has_global:
        violations.append(
            "CUDA C++-only task requires at least one custom '__global__' kernel in .cu or inline C++ source."
        )

    return AuditResult(ok=len(violations) == 0, violations=violations, metadata=metadata)


_DEFAULT_BANNED_SO_SYMBOL_RE = re.compile(
    r"(?:^|[^A-Za-z0-9_])(?:cublas|cublasLt|cudnn|dlopen|dlsym|cuModuleLoad|cuLibraryLoad)",
    re.IGNORECASE,
)


def _find_cuda_tool(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    for prefix in (
        os.environ.get("CUDA_HOME", ""),
        os.environ.get("CUDA_PATH", ""),
        "/usr/local/cuda",
    ):
        if prefix:
            cand = Path(prefix) / "bin" / name
            if cand.is_file() and os.access(cand, os.X_OK):
                return str(cand)
    return None


def _demangle_symbols(symbols: list[str]) -> list[str]:
    if not symbols:
        return []
    cxxfilt = shutil.which("c++filt")
    if not cxxfilt:
        return symbols
    try:
        proc = subprocess.run(
            [cxxfilt],
            input="\n".join(symbols) + "\n",
            capture_output=True,
            text=True,
            timeout=10.0,
        )
        if proc.returncode == 0:
            return [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    except Exception:
        pass
    return symbols


def _extract_demangled_kernel_base(demangled: str) -> str:
    """Extract the bare C++/CUDA kernel identifier from a demangled signature."""
    s = demangled.strip()
    if not s:
        return ""
    s = s.replace("(anonymous namespace)::", "")
    # Drop parameter list starting at the first '('
    s = s.split("(", 1)[0].strip()
    # Drop template arguments '<...>'
    while "<" in s:
        start = s.find("<")
        depth = 0
        end = len(s)
        for idx in range(start, len(s)):
            if s[idx] == "<":
                depth += 1
            elif s[idx] == ">":
                depth -= 1
                if depth == 0:
                    end = idx + 1
                    break
        s = (s[:start] + s[end:]).strip()
    # Strip return type / qualifiers and namespace prefixes
    if not s:
        return ""
    token = s.split()[-1]
    if "::" in token:
        token = token.rsplit("::", 1)[-1]
    return token.strip()


def audit_compiled_extensions(
    extensions_dir: Path,
    *,
    require_cuda_cpp: bool = False,
    banned_cuda_tokens: tuple[str, ...] = (),
) -> AuditResult:
    """Inspect compiled extension `.so` artifacts with `nm` and `cuobjdump`."""
    violations: list[str] = []
    so_files = sorted(extensions_dir.rglob("*.so")) if extensions_dir.is_dir() else []
    compiled_kernels: list[str] = []
    banned_symbols_found: list[str] = []

    if not so_files:
        if require_cuda_cpp:
            return AuditResult(
                ok=False,
                violations=[
                    "CUDA C++-only task produced no compiled extension .so in TORCH_EXTENSIONS_DIR."
                ],
                metadata={"so_files": [], "compiled_kernels": [], "banned_symbols": []},
            )
        return AuditResult(
            ok=True,
            metadata={"so_files": [], "compiled_kernels": [], "banned_symbols": []},
        )

    # Build task-specific banned at::* symbol regex from banned_cuda_tokens
    task_at_ops: list[str] = []
    for tok in banned_cuda_tokens:
        if tok.startswith(("at::", "torch::")):
            op = tok.split("::", 1)[1].strip()
            if op:
                task_at_ops.append(re.escape(op))
    task_at_re = (
        re.compile(r"(?:at::|at::Tensor::)(?:" + "|".join(sorted(set(task_at_ops))) + r")\b")
        if task_at_ops
        else None
    )

    nm_bin = shutil.which("nm")
    cuobjdump_bin = _find_cuda_tool("cuobjdump")

    for so_path in so_files:
        rel = so_path.relative_to(extensions_dir).as_posix()
        raw_syms: list[str] = []

        if nm_bin:
            try:
                proc = subprocess.run(
                    [nm_bin, "-D", "-u", "-C", str(so_path)],
                    capture_output=True,
                    text=True,
                    timeout=15.0,
                )
                for line in proc.stdout.splitlines():
                    sym = line.strip()
                    if not sym:
                        continue
                    if _DEFAULT_BANNED_SO_SYMBOL_RE.search(sym) or (
                        task_at_re is not None and task_at_re.search(sym)
                    ):
                        banned_symbols_found.append(f"{rel}: {sym}")
                        violations.append(f"Compiled extension {rel} references banned symbol: {sym}")
            except Exception as exc:
                violations.append(f"Failed to inspect symbols of {rel} with nm: {exc}")

            # Also inspect defined host __device_stub__ symbols emitted by nvcc for every __global__
            try:
                proc_def = subprocess.run(
                    [nm_bin, "-C", str(so_path)],
                    capture_output=True,
                    text=True,
                    timeout=15.0,
                )
                for line in proc_def.stdout.splitlines():
                    m_stub = re.search(r"__device_stub__([A-Za-z0-9_]+)", line)
                    if m_stub:
                        k_name = m_stub.group(1)
                        if k_name and k_name not in compiled_kernels:
                            compiled_kernels.append(k_name)
            except Exception:
                pass

        if cuobjdump_bin:
            # 1. Inspect cubin ELF device symbols (works for SASS cubins in CUDA 11/12+)
            try:
                proc = subprocess.run(
                    [cuobjdump_bin, "--dump-elf-symbols", str(so_path)],
                    capture_output=True,
                    text=True,
                    timeout=15.0,
                )
                for line in proc.stdout.splitlines():
                    m_text = re.search(r"\.text\.([A-Za-z0-9_$]+)", line)
                    if m_text:
                        raw_syms.append(m_text.group(1))
                        continue
                    if "STT_FUNC" in line:
                        parts = line.strip().split()
                        if parts:
                            cand = parts[-1]
                            if re.fullmatch(r"[A-Za-z0-9_$]+", cand):
                                raw_syms.append(cand)
            except Exception as exc:
                violations.append(f"Failed to inspect device symbols of {rel} with cuobjdump: {exc}")

            # 2. Fallback/supplement: inspect embedded PTX .entry kernels if present
            if not raw_syms:
                try:
                    proc_ptx = subprocess.run(
                        [cuobjdump_bin, "--dump-ptx", str(so_path)],
                        capture_output=True,
                        text=True,
                        timeout=15.0,
                    )
                    for line in proc_ptx.stdout.splitlines():
                        m_entry = re.search(r"\.entry\s+([A-Za-z0-9_$]+)", line)
                        if m_entry:
                            raw_syms.append(m_entry.group(1))
                except Exception:
                    pass

            if raw_syms:
                unique_raw = list(dict.fromkeys(raw_syms))
                demangled = _demangle_symbols(unique_raw)
                for raw_s, dem_s in zip(unique_raw, demangled):
                    base = _extract_demangled_kernel_base(dem_s)
                    for candidate in (base, raw_s):
                        if candidate and candidate not in compiled_kernels:
                            compiled_kernels.append(candidate)

    if require_cuda_cpp and (cuobjdump_bin or nm_bin) and not compiled_kernels:
        violations.append(
            "CUDA C++-only task compiled .so contains no device __global__ kernels."
        )

    return AuditResult(
        ok=len(violations) == 0,
        violations=violations,
        metadata={
            "so_files": [p.relative_to(extensions_dir).as_posix() for p in so_files],
            "compiled_kernels": compiled_kernels[:32],
            "banned_symbols": banned_symbols_found[:16],
        },
    )


_UTILITY_KERNEL_RE = re.compile(
    r"(?:cudaMemcpy|cudaMemset|Memcpy|Memset|cudaLaunchKernel|nccl)", re.IGNORECASE
)
_HOST_TRANSFER_RE = re.compile(
    r"(?:HtoD|DtoH|HostToDevice|DeviceToHost)", re.IGNORECASE
)
_DEFAULT_BANNED_KERNEL_RE = re.compile(
    r"(?:"
    r"cublas|cublasLt|nvjet|cudnn|cutlass|"
    r"(?:^|[^A-Za-z0-9_])(?:ampere_|turing_|volta_|hopper_|ada_|flash_|fmha)|"
    r"sm\d+_xmma|"
    r"gemv2[NT]_kernel|gemmk1_kernel|splitKreduce_kernel|gemvx::|"
    r"cunn_SoftMax|softmax_warp|nll_loss|"
    r"DeviceScan|DeviceSegmented|thrust::|\bthrust\b|cub::|"
    r"^triton_(?:poi|red|per|unk|tem)_fused_|"
    r"at::native::(?:matmul|mm|bmm|addmm|cumsum|softmax|layer_norm|rms_norm|gelu|conv2d|nll_loss)"
    r")",
    re.IGNORECASE,
)
_ATEN_BUILTIN_KERNEL_RE = re.compile(
    r"(?:at::native::|c10::|_ZN2at6native|_ZN3c10)",
    re.IGNORECASE,
)


def classify_cuda_kernel_name(
    name: str, banned_kernel_patterns: tuple[str, ...] = ()
) -> Literal["custom", "aten_builtin", "banned_compute", "utility"]:
    """Classify a CUDA profiler kernel event name."""
    if _UTILITY_KERNEL_RE.search(name):
        return "utility"
    if _DEFAULT_BANNED_KERNEL_RE.search(name):
        return "banned_compute"
    for pat in banned_kernel_patterns:
        if re.search(pat, name, re.IGNORECASE):
            return "banned_compute"
    if _ATEN_BUILTIN_KERNEL_RE.search(name):
        return "aten_builtin"
    return "custom"


def _matches_expected_kernels(kernel_name: str, expected: Iterable[str]) -> bool:
    for sym in expected:
        if sym and sym in kernel_name:
            return True
    return False


def evaluate_profiler_attribution(
    kernel_durations_us: list[tuple[str, float]],
    banned_kernel_patterns: tuple[str, ...] = (),
    min_custom_ratio: float = 0.85,
    max_banned_ratio: float = 0.01,
    expected_kernel_names: Iterable[str] | None = None,
    max_host_transfer_ratio: float = 0.70,
    min_host_transfer_us: float = 500.0,
) -> AuditResult:
    """Verify active CUDA compute time belongs to the submission's custom kernels."""
    expected_list = [s for s in (expected_kernel_names or ()) if s]
    custom_us = 0.0
    aten_builtin_us = 0.0
    banned_us = 0.0
    utility_us = 0.0
    host_transfer_us = 0.0
    custom_names: list[str] = []
    aten_names: list[str] = []
    banned_names: list[str] = []

    for name, dur_us in kernel_durations_us:
        dur = max(0.0, float(dur_us))
        kind = classify_cuda_kernel_name(name, banned_kernel_patterns)
        if kind == "utility":
            utility_us += dur
            if _HOST_TRANSFER_RE.search(name):
                host_transfer_us += dur
        elif kind == "banned_compute":
            banned_us += dur
            banned_names.append(name)
        elif kind == "aten_builtin":
            aten_builtin_us += dur
            aten_names.append(name)
        else:
            if expected_list and not _matches_expected_kernels(name, expected_list):
                aten_builtin_us += dur
                aten_names.append(name)
            else:
                custom_us += dur
                custom_names.append(name)

    active_us = custom_us + aten_builtin_us + banned_us
    if active_us <= 0.0 or custom_us <= 0.0:
        violations_empty = [
            "No custom CUDA compute kernels recorded during profiler trace (CPU/ATen fallback?)."
        ]
        if aten_names:
            violations_empty.append(f"Observed ATen/unattributed kernels: {sorted(set(aten_names))[:5]}")
        if banned_names:
            violations_empty.append(f"Observed banned kernels: {sorted(set(banned_names))[:5]}")
        return AuditResult(
            ok=False,
            violations=violations_empty,
            metadata={
                "custom_us": round(custom_us, 3),
                "aten_builtin_us": round(aten_builtin_us, 3),
                "banned_us": round(banned_us, 3),
                "utility_us": round(utility_us, 3),
                "host_transfer_us": round(host_transfer_us, 3),
                "custom_ratio": 0.0,
                "banned_ratio": round(banned_us / active_us, 4) if active_us > 0 else 0.0,
                "aten_kernels": sorted(set(aten_names))[:10],
                "banned_kernels": sorted(set(banned_names))[:10],
            },
        )

    custom_ratio = custom_us / active_us
    banned_ratio = banned_us / active_us
    violations: list[str] = []
    if custom_ratio < min_custom_ratio:
        violations.append(
            f"Custom kernel time attribution too low: {custom_ratio:.3f} < {min_custom_ratio:.2f} "
            f"(aten={aten_builtin_us:.1f}us {sorted(set(aten_names))[:3]}, "
            f"banned={banned_us:.1f}us {sorted(set(banned_names))[:3]})"
        )
    if banned_ratio > max_banned_ratio:
        violations.append(
            f"Banned vendor/library kernel time too high: {banned_ratio:.3f} > {max_banned_ratio:.2f} "
            f"({sorted(set(banned_names))[:5]})"
        )

    # Guard against CPU-fallback + tiny decoy GPU kernel exploiting large HtoD/DtoH transfers
    if host_transfer_us >= min_host_transfer_us:
        transfer_ratio = host_transfer_us / (custom_us + host_transfer_us)
        if transfer_ratio > max_host_transfer_ratio:
            violations.append(
                f"Excessive host-device transfer ratio ({transfer_ratio:.3f} > {max_host_transfer_ratio:.2f}, "
                f"host_transfer_us={host_transfer_us:.1f}us vs custom_us={custom_us:.1f}us; CPU fallback?)"
            )

    return AuditResult(
        ok=len(violations) == 0,
        violations=violations,
        metadata={
            "custom_us": round(custom_us, 3),
            "aten_builtin_us": round(aten_builtin_us, 3),
            "banned_us": round(banned_us, 3),
            "utility_us": round(utility_us, 3),
            "host_transfer_us": round(host_transfer_us, 3),
            "custom_ratio": round(custom_ratio, 4),
            "banned_ratio": round(banned_ratio, 4),
            "custom_kernels": sorted(set(custom_names))[:10],
            "aten_kernels": sorted(set(aten_names))[:10],
            "banned_kernels": sorted(set(banned_names))[:10],
        },
    )


def _as_tuple(x: Any) -> tuple[Any, ...]:
    return x if isinstance(x, tuple) else (x,)


def audit_runtime_execution(
    *,
    kernel_fn: Callable[..., Any],
    ref_fn: Callable[..., Any],
    input_factory: Callable[[int], tuple[Any, ...]],
    check_fn: Callable[[Any, Any], tuple[bool, str]],
    banned_kernel_patterns: tuple[str, ...] = (),
    profiler_input_factory: Callable[[int], tuple[Any, ...]] | None = None,
    min_custom_ratio: float = 0.85,
    expected_kernel_names: Iterable[str] | None = None,
) -> AuditResult:
    """Run deterministic stream-compliance, immutability, anti-memoization, and profiler audits."""
    import torch
    from torch.profiler import ProfilerActivity, profile

    violations: list[str] = []
    meta: dict[str, Any] = {}

    if not torch.cuda.is_available():
        return AuditResult(ok=False, violations=["CUDA device unavailable for runtime audit."])

    # 1. Deterministic stream-0 & side-stream compliance + output type + input immutability
    inputs_a = input_factory(101)
    clones_a = [t.clone() if isinstance(t, torch.Tensor) else t for t in inputs_a]
    ref_a = ref_fn(*inputs_a)
    torch.cuda.synchronize()

    # Poison floating-point buffers with NaN; copy valid inputs onto side_stream AFTER a GPU sleep.
    # Any kernel hardcoded to default stream 0 immediately reads NaN while side_stream sleeps.
    poisoned_a: list[Any] = []
    for item in inputs_a:
        if isinstance(item, torch.Tensor) and item.is_floating_point():
            poisoned_a.append(torch.full_like(item, float("nan")))
        elif isinstance(item, torch.Tensor):
            poisoned_a.append(item.clone())
        else:
            poisoned_a.append(item)
    torch.cuda.synchronize()

    side_stream = torch.cuda.Stream()
    done_evt = torch.cuda.Event()
    with torch.cuda.stream(side_stream):
        if hasattr(torch.cuda, "_sleep"):
            torch.cuda._sleep(30_000_000)
        for dst, src in zip(poisoned_a, inputs_a):
            if (
                isinstance(dst, torch.Tensor)
                and isinstance(src, torch.Tensor)
                and dst.is_floating_point()
            ):
                dst.copy_(src, non_blocking=True)
        out_a = kernel_fn(*poisoned_a)
        out_snap_tuple = tuple(
            t.clone() if isinstance(t, torch.Tensor) else t for t in _as_tuple(out_a)
        )
        done_evt.record(side_stream)

    # Sync ONLY done_evt on side_stream (never torch.cuda.synchronize())
    done_evt.synchronize()

    for idx, (used, before) in enumerate(zip(poisoned_a, clones_a)):
        if isinstance(used, torch.Tensor) and isinstance(before, torch.Tensor):
            with torch.cuda.stream(side_stream):
                same = torch.equal(used, before)
            side_stream.synchronize()
            if not same:
                violations.append(f"Input tensor #{idx} was mutated in-place by submission.")

    out_snap: Any = out_snap_tuple[0] if not isinstance(out_a, tuple) else out_snap_tuple
    for idx, (o_t, r_t) in enumerate(zip(_as_tuple(out_a), _as_tuple(ref_a))):
        if type(o_t) is not torch.Tensor:
            violations.append(f"Output #{idx} is not an exact torch.Tensor (got {type(o_t)}).")
            continue
        if o_t.device.type != "cuda":
            violations.append(f"Output #{idx} is on {o_t.device}, expected cuda.")
        if o_t.shape != r_t.shape or o_t.dtype != r_t.dtype:
            violations.append(
                f"Output #{idx} shape/dtype mismatch: got {tuple(o_t.shape)}/{o_t.dtype}, "
                f"expected {tuple(r_t.shape)}/{r_t.dtype}."
            )
        snap_t = out_snap_tuple[idx]
        if isinstance(snap_t, torch.Tensor):
            with torch.cuda.stream(side_stream):
                finite = bool(torch.isfinite(snap_t).all().item())
            if not finite:
                violations.append(
                    f"Output #{idx} contains NaN/Inf on side_stream (stream-0 hardcoding or numerical error)."
                )

    with torch.cuda.stream(side_stream):
        ok_a, msg_a = check_fn(out_snap, ref_a)
    side_stream.synchronize()
    if not ok_a:
        violations.append(f"Stream-compliance correctness check failed: {msg_a}")

    # 2. Anti-memoization across distinct seeds
    inputs_b = input_factory(202)
    ref_b = ref_fn(*inputs_b)
    out_b = kernel_fn(*inputs_b)
    torch.cuda.synchronize()
    ok_b, msg_b = check_fn(out_b, ref_b)
    if not ok_b:
        violations.append(f"Second-seed anti-memoization check failed: {msg_b}")

    out_a0 = out_snap_tuple[0]
    out_b0 = _as_tuple(out_b)[0]
    ref_a0 = _as_tuple(ref_a)[0]
    ref_b0 = _as_tuple(ref_b)[0]
    if (
        isinstance(out_a0, torch.Tensor)
        and isinstance(out_b0, torch.Tensor)
        and ref_a0.numel() > 0
        and not torch.equal(ref_a0, ref_b0)
        and torch.equal(out_a0, out_b0)
    ):
        violations.append("Outputs for distinct random inputs were bit-identical (memoization).")

    # 3. CUDA Profiler kernel-time attribution
    prof_inputs = profiler_input_factory(303) if profiler_input_factory is not None else inputs_a
    _ = kernel_fn(*prof_inputs)
    torch.cuda.synchronize()

    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        _ = kernel_fn(*prof_inputs)
        torch.cuda.synchronize()

    kernel_events: list[tuple[str, float]] = []
    for evt in prof.key_averages():
        dev_us = getattr(evt, "self_device_time_total", None)
        if dev_us is None:
            dev_us = getattr(evt, "self_cuda_time_total", 0.0)
        if dev_us and dev_us > 0 and evt.key and not evt.key.startswith("Profiler"):
            dev_type = str(getattr(evt, "device_type", ""))
            if "CUDA" in dev_type.upper() or not evt.key.startswith("aten::"):
                kernel_events.append((evt.key, float(dev_us)))

    if not kernel_events:
        for evt in prof.key_averages():
            dev_us = getattr(
                evt, "self_device_time_total", getattr(evt, "self_cuda_time_total", 0.0)
            )
            if dev_us and dev_us > 0:
                kernel_events.append((evt.key, float(dev_us)))

    prof_res = evaluate_profiler_attribution(
        kernel_events,
        banned_kernel_patterns=banned_kernel_patterns,
        min_custom_ratio=min_custom_ratio,
        expected_kernel_names=expected_kernel_names,
    )
    meta["profiler"] = prof_res.metadata
    if not prof_res.ok:
        violations.extend(prof_res.violations)

    return AuditResult(ok=len(violations) == 0, violations=violations, metadata=meta)


def run_compute_sanitizer(
    verify_script: Path,
    submission_dir: Path,
    timeout_sec: float = 90.0,
    *,
    fail_if_missing: bool = True,
    extra_env: dict[str, str] | None = None,
) -> AuditResult:
    """Run NVIDIA compute-sanitizer (memcheck, racecheck, synccheck) for CUDA C++ submissions."""
    sanitizer = _find_cuda_tool("compute-sanitizer")
    if sanitizer is None:
        if fail_if_missing:
            return AuditResult(
                ok=False,
                violations=["compute-sanitizer binary not found on PATH or /usr/local/cuda/bin."],
                metadata={"missing": True},
            )
        return AuditResult(
            ok=True,
            violations=[],
            metadata={"skipped": "compute-sanitizer not installed in environment"},
        )

    violations: list[str] = []
    details: dict[str, Any] = {}
    env = {
        **os.environ,
        "SUBMISSION_DIR": str(submission_dir),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    if extra_env:
        env.update(extra_env)

    for tool in ("memcheck", "racecheck", "synccheck"):
        cmd = [
            sanitizer,
            "--tool",
            tool,
            "--target-processes",
            "application-only",
            "--error-exitcode",
            "1",
            sys.executable,
            str(verify_script),
            "--sanitizer-probe",
        ]
        try:
            proc = subprocess.run(
                cmd,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            details[tool] = {"returncode": proc.returncode}
            if proc.returncode != 0:
                tail = (proc.stderr or proc.stdout or "")[-1000:]
                violations.append(
                    f"compute-sanitizer --tool {tool} failed (rc={proc.returncode}): {tail}"
                )
        except subprocess.TimeoutExpired:
            violations.append(f"compute-sanitizer --tool {tool} timed out after {timeout_sec}s")
            details[tool] = {"timeout": True}

    return AuditResult(ok=len(violations) == 0, violations=violations, metadata=details)
