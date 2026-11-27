"""Task specification and unified verification orchestrator for kernel-bench."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from .anticheat import (
    AuditResult,
    StaticAuditConfig,
    audit_runtime_execution,
    audit_submission_static,
    run_compute_sanitizer,
)
from .benchmarker import (
    ShapeBenchmarkResult,
    benchmark_shape,
    measure_peak_memory_delta,
    safe_compile,
)
from .scoring import (
    TaskScoringConfig,
    compute_reward,
    compute_roofline_utilization,
    geometric_mean,
)


@dataclass(frozen=True)
class CorrectnessCase:
    """A single hidden correctness test case."""

    name: str
    input_factory: Callable[[int], tuple[Any, ...]]
    rtol: float = 1e-2
    atol: float = 1e-2
    custom_check: Callable[[Any, Any], tuple[bool, str]] | None = None


@dataclass(frozen=True)
class BenchmarkCase:
    """A single benchmark shape with analytical bytes & FLOPs for roofline utilization."""

    name: str
    input_factory: Callable[[int], tuple[Any, ...]]
    bytes_transferred: int
    flops: int


@dataclass(frozen=True)
class TaskSpec:
    """Complete hidden verification specification for a Harbor GPU kernel task."""

    task_id: str
    tier: int
    scoring: TaskScoringConfig
    anticheat: StaticAuditConfig
    ref_fn: Callable[..., Any]
    correctness_cases: list[CorrectnessCase]
    benchmark_cases: list[BenchmarkCase]
    memory_budget_bytes: int | None = None
    compile_budget_sec: float = 90.0
    banned_kernel_patterns: tuple[str, ...] = ()
    sanitizer_case: CorrectnessCase | None = None


@dataclass
class MockBackend:
    """Deterministic CPU mock backend for validating verifier logic without an NVIDIA GPU."""

    device_name: str = "NVIDIA H100 80GB HBM3"
    benchmark_results: list[ShapeBenchmarkResult] = field(default_factory=list)
    runtime_audit: AuditResult | None = None
    sanitizer_audit: AuditResult | None = None
    peak_memory_delta_bytes: int = 0
    compile_elapsed_sec: float = 0.5
    skip_compile_import: bool = False
    forced_correct: bool | None = None


def default_tensor_check(
    out: Any, ref: Any, *, rtol: float = 1e-2, atol: float = 1e-2
) -> tuple[bool, str]:
    """Compare tensor or tuple of tensors against reference with NaN/Inf & shape guards."""
    import torch

    out_tuple = out if isinstance(out, tuple) else (out,)
    ref_tuple = ref if isinstance(ref, tuple) else (ref,)
    if len(out_tuple) != len(ref_tuple):
        return False, f"Expected {len(ref_tuple)} outputs, got {len(out_tuple)}."

    for idx, (o, r) in enumerate(zip(out_tuple, ref_tuple)):
        if type(o) is not torch.Tensor:
            return False, f"Output #{idx} must be torch.Tensor, got {type(o)}."
        if o.shape != r.shape:
            return False, f"Output #{idx} shape {tuple(o.shape)} != expected {tuple(r.shape)}."
        if o.dtype != r.dtype:
            return False, f"Output #{idx} dtype {o.dtype} != expected {r.dtype}."
        if not torch.isfinite(o).all():
            return False, f"Output #{idx} contains non-finite values."
        o_f = o.float()
        r_f = r.float()
        if not torch.allclose(o_f, r_f, rtol=rtol, atol=atol):
            max_abs = float((o_f - r_f).abs().max().item()) if o_f.numel() else 0.0
            max_rel = (
                float(((o_f - r_f).abs() / (r_f.abs() + 1e-8)).max().item())
                if o_f.numel()
                else 0.0
            )
            return (
                False,
                f"Output #{idx} mismatch (max_abs={max_abs:.5g}, max_rel={max_rel:.5g}, "
                f"rtol={rtol}, atol={atol}).",
            )
    return True, "ok"


def _configure_cuda_arch_env() -> None:
    import torch

    if "TORCH_CUDA_ARCH_LIST" in os.environ or not torch.cuda.is_available():
        return
    major, minor = torch.cuda.get_device_capability(0)
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"


def _load_submission_run(submission_dir: Path) -> Callable[..., Any]:
    kernel_path = submission_dir / "kernel.py"
    spec = importlib.util.spec_from_file_location("submission_kernel", kernel_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create import spec for {kernel_path}")
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(submission_dir))
    try:
        spec.loader.exec_module(module)
    finally:
        if sys.path and sys.path[0] == str(submission_dir):
            sys.path.pop(0)
    run_fn = getattr(module, "run", None)
    if not callable(run_fn):
        raise AttributeError("submission kernel.py must define a callable `run(...)` function.")
    return run_fn


def run_sanitizer_probe(spec: TaskSpec, submission_dir: Path) -> int:
    """Execute a single small correctness case for compute-sanitizer inspection."""
    import torch

    _configure_cuda_arch_env()
    case = spec.sanitizer_case or spec.correctness_cases[0]
    run_fn = _load_submission_run(submission_dir)
    inputs = case.input_factory(77)
    _ = run_fn(*inputs)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return 0


def run_verification(
    spec: TaskSpec,
    *,
    submission_dir: Path = Path("/workspace/submission"),
    output_dir: Path = Path("/logs/verifier"),
    verify_script: Path | None = None,
    mock_backend: MockBackend | None = None,
) -> dict[str, Any]:
    """Execute full verification pipeline and write reward.json & benchmark_report.json."""
    output_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "task_id": spec.task_id,
        "tier": spec.tier,
        "gates": {},
        "violations": [],
        "correctness_failures": [],
        "benchmarks": [],
        "device_name": "",
    }

    # 1. Static anti-cheat audit
    static_res = audit_submission_static(submission_dir, spec.anticheat)
    anticheat_ok = static_res.ok
    if not static_res.ok:
        report["violations"].extend(static_res.violations)
    report["gates"]["static_anticheat"] = asdict(static_res)

    compiled_ok = False
    compile_budget_ok = False
    correct = False
    sanitizer_ok = True
    memory_ok = True
    speedup_vs_eager = 0.0
    speedup_vs_strong = 0.0
    roofline_util = 0.0
    run_fn: Callable[..., Any] | None = None

    if anticheat_ok:
        # 2. Import & compile submission within compile_budget_sec
        if mock_backend is not None and mock_backend.skip_compile_import:
            compiled_ok = True
            compile_budget_ok = mock_backend.compile_elapsed_sec <= spec.compile_budget_sec
            run_fn = spec.ref_fn
            report["compile_elapsed_sec"] = mock_backend.compile_elapsed_sec
        else:
            try:
                _configure_cuda_arch_env()
                t0 = time.monotonic()
                run_fn = _load_submission_run(submission_dir)
                # Trigger first-call JIT compilation on first correctness shape
                first_case = spec.correctness_cases[0]
                first_inputs = first_case.input_factory(42)
                _ = run_fn(*first_inputs)
                if mock_backend is None:
                    import torch

                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                elapsed = time.monotonic() - t0
                compiled_ok = True
                compile_budget_ok = elapsed <= spec.compile_budget_sec
                report["compile_elapsed_sec"] = round(elapsed, 3)
                if not compile_budget_ok:
                    report["violations"].append(
                        f"Compile/warmup took {elapsed:.2f}s > budget {spec.compile_budget_sec:.1f}s"
                    )
            except Exception as exc:
                report["violations"].append(f"Compilation/import failed: {exc}")

    # 3. Hidden correctness suite
    if compiled_ok and compile_budget_ok and run_fn is not None:
        if mock_backend is not None and mock_backend.forced_correct is not None:
            correct = mock_backend.forced_correct
            if not correct:
                report["correctness_failures"].append("Mocked correctness failure.")
        else:
            all_correct = True
            for idx, case in enumerate(spec.correctness_cases):
                try:
                    inputs = case.input_factory(1000 + idx)
                    ref_out = spec.ref_fn(*inputs)
                    sub_out = run_fn(*inputs)
                    if mock_backend is None:
                        import torch

                        if torch.cuda.is_available():
                            torch.cuda.synchronize()
                    checker = case.custom_check or (
                        lambda o, r, rt=case.rtol, at=case.atol: default_tensor_check(
                            o, r, rtol=rt, atol=at
                        )
                    )
                    ok, msg = checker(sub_out, ref_out)
                    if not ok:
                        all_correct = False
                        report["correctness_failures"].append(f"{case.name}: {msg}")
                except Exception as exc:
                    all_correct = False
                    report["correctness_failures"].append(f"{case.name}: raised {exc}")
            correct = all_correct

    # 4. Runtime anti-cheat (stream, immutability, anti-memoization, profiler attribution)
    if compiled_ok and compile_budget_ok and correct and run_fn is not None:
        if mock_backend is not None and mock_backend.runtime_audit is not None:
            rt_res = mock_backend.runtime_audit
        else:
            probe_case = spec.correctness_cases[0]
            checker = probe_case.custom_check or (
                lambda o, r, rt=probe_case.rtol, at=probe_case.atol: default_tensor_check(
                    o, r, rtol=rt, atol=at
                )
            )
            rt_res = audit_runtime_execution(
                kernel_fn=run_fn,
                ref_fn=spec.ref_fn,
                input_factory=probe_case.input_factory,
                check_fn=checker,
                banned_kernel_patterns=spec.banned_kernel_patterns,
                profiler_input_factory=(
                    spec.benchmark_cases[0].input_factory if spec.benchmark_cases else None
                ),
            )
        report["gates"]["runtime_anticheat"] = asdict(rt_res)
        if not rt_res.ok:
            anticheat_ok = False
            report["violations"].extend(rt_res.violations)

    # 5. compute-sanitizer gate for CUDA C++ tasks
    if compiled_ok and compile_budget_ok and correct and anticheat_ok and spec.anticheat.require_cuda_cpp:
        if mock_backend is not None and mock_backend.sanitizer_audit is not None:
            san_res = mock_backend.sanitizer_audit
        elif verify_script is not None:
            san_res = run_compute_sanitizer(verify_script, submission_dir)
        else:
            san_res = AuditResult(ok=True, metadata={"skipped": "no verify_script"})
        sanitizer_ok = san_res.ok
        report["gates"]["compute_sanitizer"] = asdict(san_res)
        if not sanitizer_ok:
            report["violations"].extend(san_res.violations)

    # 6. Peak VRAM budget check
    if compiled_ok and compile_budget_ok and correct and anticheat_ok and sanitizer_ok and run_fn is not None:
        if spec.memory_budget_bytes is not None:
            if mock_backend is not None:
                delta_bytes = mock_backend.peak_memory_delta_bytes
            else:
                import torch

                largest_case = spec.benchmark_cases[-1]
                mem_inputs = largest_case.input_factory(555)
                delta_bytes = measure_peak_memory_delta(run_fn, mem_inputs)
                del mem_inputs
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            memory_ok = delta_bytes <= spec.memory_budget_bytes
            report["peak_memory_delta_bytes"] = delta_bytes
            report["memory_budget_bytes"] = spec.memory_budget_bytes
            if not memory_ok:
                report["violations"].append(
                    f"Peak VRAM delta {delta_bytes} bytes > budget {spec.memory_budget_bytes} bytes"
                )

    # 7. Live interleaved GPU benchmarking
    if (
        compiled_ok
        and compile_budget_ok
        and correct
        and anticheat_ok
        and sanitizer_ok
        and memory_ok
        and run_fn is not None
    ):
        if mock_backend is not None:
            device_name = mock_backend.device_name
            bench_results = list(mock_backend.benchmark_results)
        else:
            import torch

            device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
            compiled_ref = safe_compile(spec.ref_fn)
            bench_results = []
            try:
                for b_case in spec.benchmark_cases:
                    sample_inp = b_case.input_factory(9000)
                    inp_bytes = sum(
                        t.numel() * t.element_size()
                        for t in sample_inp
                        if isinstance(t, torch.Tensor)
                    )
                    pool_len = 4 if inp_bytes > 128 * 1024 * 1024 else 8
                    pool = [sample_inp] + [
                        b_case.input_factory(9000 + i) for i in range(1, pool_len)
                    ]
                    # Use generous tolerance for post-timing sanity spot-check
                    spot_check = lambda o, r: default_tensor_check(o, r, rtol=5e-2, atol=5e-2)
                    res = benchmark_shape(
                        name=b_case.name,
                        eager_fn=spec.ref_fn,
                        compiled_fn=compiled_ref,
                        sub_fn=run_fn,
                        input_pool=pool,
                        check_fn=spot_check,
                        bytes_transferred=b_case.bytes_transferred,
                        flops=b_case.flops,
                    )
                    bench_results.append(res)
                    del pool, sample_inp
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
            except Exception as exc:
                anticheat_ok = False
                report["violations"].append(f"Benchmarking failed: {exc}")
                bench_results = []

        report["device_name"] = device_name
        report["benchmarks"] = [asdict(r) for r in bench_results]

        if bench_results:
            speedup_vs_eager = geometric_mean([r.speedup_vs_eager for r in bench_results])
            speedup_vs_strong = geometric_mean([r.speedup_vs_strong for r in bench_results])
            utils = [
                compute_roofline_utilization(
                    latency_ms=r.submission_ms,
                    bytes_transferred=r.bytes_transferred,
                    flops=r.flops,
                    roofline_mode=spec.scoring.roofline_mode,
                    device_name=device_name,
                )
                for r in bench_results
            ]
            roofline_util = sum(utils) / len(utils)

    reward_dict = compute_reward(
        compiled_ok=compiled_ok,
        anticheat_ok=anticheat_ok,
        sanitizer_ok=sanitizer_ok,
        compile_budget_ok=compile_budget_ok,
        correct=correct,
        memory_ok=memory_ok,
        speedup_vs_eager=speedup_vs_eager,
        speedup_vs_strong=speedup_vs_strong,
        roofline_util=roofline_util,
        config=spec.scoring,
    )
    report["reward"] = reward_dict

    (output_dir / "reward.json").write_text(json.dumps(reward_dict, indent=2) + "\n")
    (output_dir / "benchmark_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
