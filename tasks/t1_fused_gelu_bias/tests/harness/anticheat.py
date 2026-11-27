"""Multi-layer static and runtime anti-cheat enforcement for kernel-bench."""

from __future__ import annotations

import ast
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal


@dataclass(frozen=True)
class StaticAuditConfig:
    """Configuration for static AST and file-tree inspection."""

    require_cuda_cpp: bool = False
    ban_matmul_operator: bool = False
    banned_python_calls: tuple[str, ...] = ()
    banned_method_names: tuple[str, ...] = ()
    banned_cuda_tokens: tuple[str, ...] = (
        "cublas",
        "cudnn",
        "thrust::",
        "cub::",
        "dlopen",
        "dlsym",
        "at::matmul",
        "torch::matmul",
        "torch::mm",
        "at::mm",
        "at::bmm",
        "torch::bmm",
        "torch::cumsum",
        "at::cumsum",
        "at::_scaled_dot_product",
    )


@dataclass
class AuditResult:
    """Result of a static, runtime, or sanitizer audit."""

    ok: bool
    violations: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


_FORBIDDEN_BINARY_EXTS = {".so", ".o", ".a", ".cubin", ".fatbin", ".dll", ".dylib"}

_GLOBAL_BANNED_CALLS = {
    "torch.compile",
    "torch._inductor",
    "torch.jit.script",
    "torch.jit.trace",
    "ctypes.CDLL",
    "ctypes.PyDLL",
    "ctypes.cdll",
    "cffi.FFI",
    "exec",
    "eval",
    "__import__",
}

_GLOBAL_BANNED_MODULES = {
    "torch._inductor",
    "cffi",
}

_CUDA_SOURCE_EXTS = {".cu", ".cuh", ".cpp", ".cc", ".cxx", ".h", ".hpp"}


def _strip_cpp_comments(source: str) -> str:
    """Remove C/C++ line and block comments so comment text doesn't false-positive."""
    no_block = re.sub(r"/\*.*?\*/", " ", source, flags=re.DOTALL)
    no_line = re.sub(r"//[^\n]*", " ", no_block)
    return no_line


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


def _extract_string_literals(tree: ast.AST) -> list[str]:
    strings: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if len(node.value) >= 24:
                strings.append(node.value)
    return strings


def audit_submission_static(submission_dir: Path, config: StaticAuditConfig) -> AuditResult:
    """Inspect all files in submission_dir for binary cheats, banned calls, and CUDA rules."""
    violations: list[str] = []
    metadata: dict[str, Any] = {
        "python_files": [],
        "cuda_files": [],
        "has_cuda_global": False,
    }

    if not submission_dir.exists() or not submission_dir.is_dir():
        return AuditResult(ok=False, violations=["Submission directory does not exist."])

    kernel_py = submission_dir / "kernel.py"
    if not kernel_py.is_file():
        return AuditResult(ok=False, violations=["Missing required entrypoint kernel.py."])

    py_files: list[Path] = []
    cuda_files: list[Path] = []

    for path in sorted(submission_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(submission_dir)
        # Allow Python's own __pycache__/*.pyc if agent tested locally, but ban orphan .pyc
        if "__pycache__" in rel.parts and path.suffix == ".pyc":
            continue
        if path.suffix in _FORBIDDEN_BINARY_EXTS or (
            path.suffix == ".pyc" and "__pycache__" not in rel.parts
        ):
            violations.append(f"Forbidden precompiled binary artifact: {rel.as_posix()}")
            continue
        if path.suffix == ".ptx":
            if not path.with_suffix(".cu").exists():
                violations.append(f"Standalone .ptx without matching .cu source: {rel.as_posix()}")
        if path.suffix == ".py":
            py_files.append(path)
        elif path.suffix in _CUDA_SOURCE_EXTS:
            cuda_files.append(path)

    metadata["python_files"] = [p.relative_to(submission_dir).as_posix() for p in py_files]
    metadata["cuda_files"] = [p.relative_to(submission_dir).as_posix() for p in cuda_files]

    banned_calls = set(_GLOBAL_BANNED_CALLS) | set(config.banned_python_calls)
    # Normalize torch.nn.functional aliases
    expanded_banned: set[str] = set()
    for item in banned_calls:
        expanded_banned.add(item)
        if item.startswith("F."):
            expanded_banned.add("torch.nn.functional." + item[2:])
        elif item.startswith("torch.nn.functional."):
            expanded_banned.add("F." + item[len("torch.nn.functional.") :])

    inline_cpp_blobs: list[tuple[str, str]] = []
    has_triton_import = False

    for py_path in py_files:
        rel_name = py_path.relative_to(submission_dir).as_posix()
        try:
            src = py_path.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=rel_name)
        except Exception as exc:
            violations.append(f"Failed to parse Python file {rel_name}: {exc}")
            continue

        aliases: dict[str, str] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    as_name = alias.asname or alias.name.split(".")[0]
                    # For dotted imports without alias (e.g. `import torch.nn.functional`),
                    # Python binds the top-level name (`torch`), not the full path.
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

        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if (
                    isinstance(node.func, ast.Attribute)
                    and node.func.attr in config.banned_method_names
                ):
                    violations.append(
                        f"{rel_name}: Banned tensor/object method '.{node.func.attr}()'"
                    )
                dotted = _resolve_dotted_name(node.func, aliases)
                if dotted:
                    matched = _matches_prefix(dotted, expanded_banned)
                    if matched:
                        violations.append(f"{rel_name}: Banned call '{dotted}' (matches '{matched}')")
                    if dotted == "importlib.import_module" and node.args:
                        arg0 = node.args[0]
                        if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                            if _matches_prefix(arg0.value, _GLOBAL_BANNED_MODULES | expanded_banned):
                                violations.append(
                                    f"{rel_name}: Banned dynamic import '{arg0.value}'"
                                )
                    if dotted == "getattr" and len(node.args) >= 2:
                        target_name = _resolve_dotted_name(node.args[0], aliases) or ""
                        if target_name in {
                            "torch",
                            "torch.nn.functional",
                            "F",
                            "torch.ops",
                            "torch.Tensor",
                        }:
                            attr_arg = node.args[1]
                            if isinstance(attr_arg, ast.Constant) and isinstance(
                                attr_arg.value, str
                            ):
                                full_attr = f"{target_name}.{attr_arg.value}"
                                if _matches_prefix(full_attr, expanded_banned):
                                    violations.append(
                                        f"{rel_name}: Banned getattr access '{full_attr}'"
                                    )
                            else:
                                violations.append(
                                    f"{rel_name}: Dynamic getattr() on '{target_name}' is disallowed"
                                )
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Subscript):
                        base = _resolve_dotted_name(target.value, aliases)
                        if base == "sys.modules":
                            violations.append(f"{rel_name}: Mutating sys.modules is disallowed")
                    elif isinstance(target, ast.Attribute):
                        dotted = _resolve_dotted_name(target, aliases)
                        if dotted and (
                            dotted.startswith("torch.cuda.Event")
                            or dotted.startswith("torch.nn.functional.")
                        ):
                            violations.append(f"{rel_name}: Monkeypatching '{dotted}' is disallowed")
            elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
                if config.ban_matmul_operator:
                    violations.append(
                        f"{rel_name}: Matrix-multiply operator '@' is banned for this task"
                    )

        for blob in _extract_string_literals(tree):
            if "__global__" in blob or "cuda" in blob.lower() or "#include" in blob:
                inline_cpp_blobs.append((f"{rel_name} (inline C++/CUDA)", blob))

    if config.require_cuda_cpp and has_triton_import:
        violations.append("Triton is banned on this CUDA C++-only task.")

    cpp_sources: list[tuple[str, str]] = []
    for cu_path in cuda_files:
        rel_name = cu_path.relative_to(submission_dir).as_posix()
        cpp_sources.append((rel_name, cu_path.read_text(encoding="utf-8", errors="replace")))
    cpp_sources.extend(inline_cpp_blobs)

    has_global = False
    for src_name, raw_src in cpp_sources:
        cleaned = _strip_cpp_comments(raw_src)
        if "__global__" in cleaned:
            has_global = True
        lowered = cleaned.lower()
        for token in config.banned_cuda_tokens:
            if token.lower() in lowered:
                violations.append(f"{src_name}: Banned CUDA/C++ token '{token}'")

    metadata["has_cuda_global"] = has_global
    if config.require_cuda_cpp and not has_global:
        violations.append(
            "CUDA C++-only task requires at least one custom '__global__' kernel in .cu or inline C++ source."
        )

    return AuditResult(ok=len(violations) == 0, violations=violations, metadata=metadata)


_UTILITY_KERNEL_RE = re.compile(
    r"(?:cudaMemcpy|cudaMemset|Memcpy|Memset|cudaLaunchKernel|nccl)", re.IGNORECASE
)
_DEFAULT_BANNED_KERNEL_RE = re.compile(
    r"(?:cublas|cublasLt|nvjet|cudnn|cutlass_80_tensorop|cutlass_75_tensorop|"
    r"sm80_xmma|sm90_xmma|flash_fwd|flash_bwd|fmha|cunn_SoftMax|"
    r"at::native::(?:matmul|mm|bmm|cumsum|softmax|layer_norm|rms_norm))",
    re.IGNORECASE,
)


def classify_cuda_kernel_name(
    name: str, banned_kernel_patterns: tuple[str, ...] = ()
) -> Literal["custom", "banned_compute", "utility"]:
    """Classify a CUDA profiler kernel event name as custom, banned_compute, or utility."""
    if _UTILITY_KERNEL_RE.search(name):
        return "utility"
    if _DEFAULT_BANNED_KERNEL_RE.search(name):
        return "banned_compute"
    for pat in banned_kernel_patterns:
        if re.search(pat, name, re.IGNORECASE):
            return "banned_compute"
    return "custom"


def evaluate_profiler_attribution(
    kernel_durations_us: list[tuple[str, float]],
    banned_kernel_patterns: tuple[str, ...] = (),
    min_custom_ratio: float = 0.85,
    max_banned_ratio: float = 0.01,
) -> AuditResult:
    """Verify that >= 85% of active CUDA compute time belongs to custom kernels."""
    custom_us = 0.0
    banned_us = 0.0
    utility_us = 0.0
    custom_names: list[str] = []
    banned_names: list[str] = []

    for name, dur_us in kernel_durations_us:
        dur = max(0.0, float(dur_us))
        kind = classify_cuda_kernel_name(name, banned_kernel_patterns)
        if kind == "utility":
            utility_us += dur
        elif kind == "banned_compute":
            banned_us += dur
            banned_names.append(name)
        else:
            custom_us += dur
            custom_names.append(name)

    active_us = custom_us + banned_us
    if active_us <= 0.0:
        return AuditResult(
            ok=False,
            violations=["No active CUDA compute kernels recorded during profiler trace (CPU fallback?)."],
            metadata={"custom_us": 0.0, "banned_us": 0.0, "utility_us": utility_us},
        )

    custom_ratio = custom_us / active_us
    banned_ratio = banned_us / active_us
    violations: list[str] = []
    if custom_ratio < min_custom_ratio:
        violations.append(
            f"Custom kernel time attribution too low: {custom_ratio:.3f} < {min_custom_ratio:.2f} "
            f"(banned kernels: {sorted(set(banned_names))[:5]})"
        )
    if banned_ratio > max_banned_ratio:
        violations.append(
            f"Banned vendor/library kernel time too high: {banned_ratio:.3f} > {max_banned_ratio:.2f} "
            f"({sorted(set(banned_names))[:5]})"
        )

    return AuditResult(
        ok=len(violations) == 0,
        violations=violations,
        metadata={
            "custom_us": round(custom_us, 3),
            "banned_us": round(banned_us, 3),
            "utility_us": round(utility_us, 3),
            "custom_ratio": round(custom_ratio, 4),
            "banned_ratio": round(banned_ratio, 4),
            "custom_kernels": sorted(set(custom_names))[:10],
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
) -> AuditResult:
    """Run stream-compliance, type, immutability, anti-memoization, and profiler audits."""
    import torch
    from torch.profiler import ProfilerActivity, profile

    violations: list[str] = []
    meta: dict[str, Any] = {}

    if not torch.cuda.is_available():
        return AuditResult(ok=False, violations=["CUDA device unavailable for runtime audit."])

    # 1. Non-default CUDA stream compliance + output type + input immutability
    inputs_a = input_factory(101)
    clones_a = [t.clone() if isinstance(t, torch.Tensor) else t for t in inputs_a]
    ref_a = ref_fn(*inputs_a)

    side_stream = torch.cuda.Stream()
    with torch.cuda.stream(side_stream):
        out_a = kernel_fn(*inputs_a)
    side_stream.synchronize()

    for idx, (orig, before) in enumerate(zip(inputs_a, clones_a)):
        if isinstance(orig, torch.Tensor) and isinstance(before, torch.Tensor):
            if not torch.equal(orig, before):
                violations.append(f"Input tensor #{idx} was mutated in-place by submission.")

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
        if not torch.isfinite(o_t).all():
            violations.append(f"Output #{idx} contains NaN or Inf values.")

    ok_a, msg_a = check_fn(out_a, ref_a)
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

    # Ensure outputs are not stale cached copies of output A
    out_a0 = _as_tuple(out_a)[0]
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

    # 3. CUDA Profiler kernel-time attribution (run on a realistic benchmark shape when provided)
    prof_inputs = profiler_input_factory(303) if profiler_input_factory is not None else inputs_a
    # Warmup once before profiling so JIT/compile kernels are separated from steady-state dispatch
    _ = kernel_fn(*prof_inputs)
    torch.cuda.synchronize()

    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        _ = kernel_fn(*prof_inputs)
        torch.cuda.synchronize()

    kernel_events: list[tuple[str, float]] = []
    for evt in prof.key_averages():
        # PyTorch 2.x uses device_time_total (or self_cuda_time_total on older builds)
        dev_us = getattr(evt, "self_device_time_total", None)
        if dev_us is None:
            dev_us = getattr(evt, "self_cuda_time_total", 0.0)
        if dev_us and dev_us > 0 and evt.key and not evt.key.startswith("Profiler"):
            # Exclude aten:: wrapper rows when real CUDA kernel rows exist;
            # keep device kernel rows (device_type == CUDA) or any explicit kernel launch
            dev_type = str(getattr(evt, "device_type", ""))
            if "CUDA" in dev_type.upper() or not evt.key.startswith("aten::"):
                kernel_events.append((evt.key, float(dev_us)))

    if not kernel_events:
        # Fallback: inspect all events with positive device time
        for evt in prof.key_averages():
            dev_us = getattr(evt, "self_device_time_total", getattr(evt, "self_cuda_time_total", 0.0))
            if dev_us and dev_us > 0:
                kernel_events.append((evt.key, float(dev_us)))

    prof_res = evaluate_profiler_attribution(kernel_events, banned_kernel_patterns)
    meta["profiler"] = prof_res.metadata
    if not prof_res.ok:
        violations.extend(prof_res.violations)

    return AuditResult(ok=len(violations) == 0, violations=violations, metadata=meta)


def run_compute_sanitizer(
    verify_script: Path,
    submission_dir: Path,
    timeout_sec: float = 90.0,
) -> AuditResult:
    """Run NVIDIA compute-sanitizer (memcheck + racecheck) for CUDA C++ submissions."""
    sanitizer = shutil.which("compute-sanitizer")
    if sanitizer is None:
        return AuditResult(
            ok=True,
            violations=[],
            metadata={"skipped": "compute-sanitizer not installed in environment"},
        )

    violations: list[str] = []
    details: dict[str, Any] = {}
    env = {**os.environ, "SUBMISSION_DIR": str(submission_dir)}

    for tool in ("memcheck", "racecheck"):
        cmd = [
            sanitizer,
            "--tool",
            tool,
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
                violations.append(f"compute-sanitizer --tool {tool} failed (rc={proc.returncode}): {tail}")
        except subprocess.TimeoutExpired:
            violations.append(f"compute-sanitizer --tool {tool} timed out after {timeout_sec}s")
            details[tool] = {"timeout": True}

    return AuditResult(ok=len(violations) == 0, violations=violations, metadata=details)
