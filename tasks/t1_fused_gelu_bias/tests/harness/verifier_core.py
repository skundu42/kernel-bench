"""Task specification and unified verification orchestrator for kernel-bench."""

from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .anticheat import (
    AuditResult,
    StaticAuditConfig,
    audit_compiled_extensions,
    audit_runtime_execution,
    audit_submission_static,
    evaluate_profiler_attribution,
    run_compute_sanitizer,
)
from .benchmarker import (
    ShapeBenchmarkResult,
    _allocate_l2_flush_buffer,
    benchmark_shape,
    measure_gpu_empirical_peaks,
    measure_peak_memory_delta,
    safe_compile,
    summarize_samples,
    trimmed_iqr_median,
    warmup_compiled_fn,
)
from .scoring import (
    TaskScoringConfig,
    compute_reward,
    compute_roofline_utilization,
    geometric_mean,
)
from .worker import SubmissionWorker, _mutate_first_float_inplace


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
    custom_check: Callable[[Any, Any], tuple[bool, str]] | None = None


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
    strong_ref_fn: Callable[..., Any] | None = None
    memory_budget_bytes: int | None = None
    compile_budget_sec: float = 150.0
    banned_kernel_patterns: tuple[str, ...] = ()
    sanitizer_case: CorrectnessCase | None = None
    sanitizer_cases: list[CorrectnessCase] | None = None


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
        r_f = r.float().to(device=o_f.device)
        if not torch.allclose(o_f, r_f, rtol=rtol, atol=atol):
            max_abs = float((o_f - r_f).abs().max().item()) if o_f.numel() else 0.0
            max_rel = (
                float(((o_f - r_f).abs() / (r_f.abs() + 1e-8)).max().item())
                if o_f.numel()
                else 0.0
            )
            return (
                False,
                (
                    f"Output #{idx} mismatch (max_abs={max_abs:.5g}, max_rel={max_rel:.5g}, "
                    f"rtol={rtol}, atol={atol})."
                ),
            )
    return True, "ok"


def _as_tuple(x: Any) -> tuple[Any, ...]:
    return x if isinstance(x, tuple) else (x,)


def _case_checker(case: CorrectnessCase) -> Callable[[Any, Any], tuple[bool, str]]:
    if case.custom_check is not None:
        return case.custom_check
    return lambda o, r, rt=case.rtol, at=case.atol: default_tensor_check(o, r, rtol=rt, atol=at)


def _configure_cuda_arch_env() -> None:
    import torch

    if not torch.cuda.is_available():
        return
    # Override container-wide multi-arch defaults (e.g. "7.0;7.5;8.0;8.6;8.9;9.0+PTX")
    # so nvcc compiles only for the live verifier GPU instead of 6+ architectures.
    if os.environ.get("KERNEL_BENCH_KEEP_ARCH_LIST") == "1":
        return
    major, minor = torch.cuda.get_device_capability(0)
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"


def _load_submission_run(submission_dir: Path) -> Callable[..., Any]:
    kernel_path = submission_dir / "kernel.py"
    spec = importlib.util.spec_from_file_location("submission_kernel", kernel_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create import spec for {kernel_path}")
    module = importlib.util.module_from_spec(spec)
    prev_dont_write = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(submission_dir))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = prev_dont_write
        if sys.path and sys.path[0] == str(submission_dir):
            sys.path.pop(0)
    run_fn = getattr(module, "run", None)
    if not callable(run_fn):
        raise AttributeError("submission kernel.py must define a callable `run(...)` function.")
    return run_fn


def run_sanitizer_probe(spec: TaskSpec, submission_dir: Path) -> int:
    """Execute multiple correctness cases under compute-sanitizer and verify exact outputs."""
    import torch

    _configure_cuda_arch_env()
    if spec.sanitizer_cases:
        cases = list(spec.sanitizer_cases)
    elif spec.sanitizer_case is not None:
        cases = [spec.sanitizer_case]
    else:
        cases = list(spec.correctness_cases[: min(3, len(spec.correctness_cases))])

    run_fn = _load_submission_run(submission_dir)
    for idx, case in enumerate(cases):
        inputs = case.input_factory(77 + idx * 13)
        ref_out = spec.ref_fn(*inputs)
        sub_out = run_fn(*inputs)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        checker = _case_checker(case)
        ok, msg = checker(sub_out, ref_out)
        if not ok:
            sys.stderr.write(f"Sanitizer probe correctness failure on {case.name}: {msg}\n")
            return 1
    return 0


def _benchmark_shape_isolated(
    *,
    worker: SubmissionWorker,
    b_case: BenchmarkCase,
    eager_fn: Callable[..., Any],
    compiled_fn: Callable[..., Any],
    ref_fn_for_check: Callable[..., Any],
    check_fn: Callable[[Any, Any], tuple[bool, str]],
    rounds: int = 6,
    min_round_ms: float = 60.0,
    min_reps: int = 8,
    max_reps: int = 80,
    flush_l2: bool = True,
    adaptive_cv_threshold: float = 0.05,
    adaptive_extra_rounds: int = 3,
) -> ShapeBenchmarkResult:
    """Interleaved benchmarking with Coordinator running reference & SIGSTOP-isolated Worker running sub."""
    import torch

    sample_inp = b_case.input_factory(9000)
    inp_bytes = sum(
        t.numel() * t.element_size() for t in sample_inp if isinstance(t, torch.Tensor)
    )
    pool_len = 2 if inp_bytes > 128 * 1024 * 1024 else 4
    pool = [sample_inp] + [b_case.input_factory(9000 + i) for i in range(1, pool_len)]

    bench_stream = torch.cuda.Stream()
    l2_buf = _allocate_l2_flush_buffer() if flush_l2 else None

    # Measure L2 flush baseline cost for wall-clock consistency checks
    l2_flush_ms = 0.0
    if l2_buf is not None:
        s_evt = torch.cuda.Event(enable_timing=True)
        e_evt = torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(bench_stream):
            l2_buf.zero_()
            s_evt.record(bench_stream)
            for _ in range(4):
                l2_buf.zero_()
            e_evt.record(bench_stream)
        bench_stream.synchronize()
        l2_flush_ms = float(s_evt.elapsed_time(e_evt)) / 4.0

    # Warm up reference functions while pausing worker so it cannot interfere
    worker.pause()
    try:
        effective_compiled = warmup_compiled_fn(compiled_fn, eager_fn, pool[0])
        t_warm = time.monotonic()
        w_i = 0
        with torch.cuda.stream(bench_stream):
            while w_i < 10 or (time.monotonic() - t_warm) * 1000.0 < 150.0:
                inp = pool[w_i % len(pool)]
                _ = eager_fn(*inp)
                _ = effective_compiled(*inp)
                w_i += 1
                if w_i % 4 == 0:
                    bench_stream.synchronize()
                if w_i >= 200:
                    break
        bench_stream.synchronize()

        p_start = torch.cuda.Event(enable_timing=True)
        p_end = torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(bench_stream):
            p_start.record(bench_stream)
            for i in range(4):
                _ = effective_compiled(*pool[i % len(pool)])
            p_end.record(bench_stream)
        bench_stream.synchronize()
        est_ms = max(0.02, float(p_start.elapsed_time(p_end)) / 4.0)
    finally:
        worker.resume()

    reps_per_round = max(min_reps, min(max_reps, int(math.ceil(min_round_ms / est_ms))))
    start_evts = [torch.cuda.Event(enable_timing=True) for _ in range(reps_per_round)]
    end_evts = [torch.cuda.Event(enable_timing=True) for _ in range(reps_per_round)]

    # Load pool & warm up submission inside isolated worker
    worker.bench_load_pool(pool, warmup=10, warmup_ms=150.0, flush_l2=flush_l2)

    timings: dict[str, list[float]] = {"eager": [], "compiled": [], "sub": []}
    pure_wall_checks: list[tuple[float, float]] = []
    order = ("eager", "compiled", "sub")
    checked_timed_output = False

    def _run_round(r_idx: int, base_pool: list[tuple[Any, ...]] = pool) -> None:
        nonlocal checked_timed_output
        # Refresh round inputs on odd rounds for smaller shapes to break static-pool caching
        use_fresh = (r_idx % 2 == 1) and (inp_bytes <= 64 * 1024 * 1024)
        round_pool = [b_case.input_factory(9200 + r_idx * 16 + i) for i in range(2)] if use_fresh else base_pool

        rotated = order[r_idx % 3 :] + order[: r_idx % 3]
        for label in rotated:
            if label in ("eager", "compiled"):
                fn = eager_fn if label == "eager" else effective_compiled
                worker.pause()
                try:
                    with torch.cuda.stream(bench_stream):
                        for rep in range(reps_per_round):
                            inp = round_pool[(r_idx * reps_per_round + rep) % len(round_pool)]
                            if l2_buf is not None:
                                l2_buf.zero_()
                            start_evts[rep].record(bench_stream)
                            _ = fn(*inp)
                            end_evts[rep].record(bench_stream)
                    bench_stream.synchronize()
                    for rep in range(reps_per_round):
                        timings[label].append(float(start_evts[rep].elapsed_time(end_evts[rep])))
                finally:
                    worker.resume()
            else:
                capture_rep = (reps_per_round - 1) if not checked_timed_output else None
                sub_times, _worker_wall_ms, coord_wall_ms, captured_out = worker.bench_round(
                    round_idx=r_idx,
                    reps=reps_per_round,
                    flush_l2=flush_l2,
                    capture_rep=capture_rep,
                    round_pool=round_pool if use_fresh else None,
                )
                timings["sub"].extend(sub_times)
                if capture_rep is None and not use_fresh:
                    pure_wall_checks.append((coord_wall_ms, sum(sub_times)))
                if capture_rep is not None and captured_out is not None:
                    checked_inp = round_pool[(r_idx * reps_per_round + capture_rep) % len(round_pool)]
                    with torch.cuda.stream(bench_stream):
                        ref_out = ref_fn_for_check(*checked_inp)
                    bench_stream.synchronize()
                    ok, msg = check_fn(captured_out, ref_out)
                    if not ok:
                        raise RuntimeError(
                            f"Timed submission output failed verification on bench_stream: {msg}"
                        )
                    checked_timed_output = True

    try:
        total_rounds = max(3, int(rounds))
        for r in range(total_rounds):
            _run_round(r)

        _, _, _, sub_cv, _, _, _ = summarize_samples(timings["sub"])
        if sub_cv > adaptive_cv_threshold and adaptive_extra_rounds > 0:
            for extra_r in range(total_rounds, total_rounds + adaptive_extra_rounds):
                _run_round(extra_r)

        # Wall-clock vs reported CUDA event consistency check (catches forged Event.elapsed_time)
        if pure_wall_checks:
            med_coord_wall = trimmed_iqr_median([w for w, _ in pure_wall_checks])
            med_sum_evt = trimmed_iqr_median([e for _, e in pure_wall_checks])
            expected_round_ms = med_sum_evt + reps_per_round * l2_flush_ms
            if med_coord_wall > max(expected_round_ms * 3.0 + 40.0, 60.0):
                raise RuntimeError(
                    f"Reported CUDA event time ({med_sum_evt:.3f}ms) inconsistent with synced wall time "
                    f"({med_coord_wall:.3f}ms, expected ~{expected_round_ms:.3f}ms; event tampering?)."
                )

        # In-place multi-element buffer mutation spot-check on pool[0] (same data_ptr)
        did_mut, sub_mut_out = worker.bench_spot_check()
        if did_mut and sub_mut_out is not None:
            backups, _ = _mutate_first_float_inplace(pool[0])
            torch.cuda.synchronize()
            try:
                with torch.cuda.stream(bench_stream):
                    ref_mut_out = ref_fn_for_check(*pool[0])
                bench_stream.synchronize()
                ok, msg = check_fn(sub_mut_out, ref_mut_out)
                if not ok:
                    raise RuntimeError(
                        f"Post-timing in-place mutated-input check failed (cached output?): {msg}"
                    )
            finally:
                with torch.no_grad():
                    for orig, saved in backups:
                        orig.copy_(saved)
                torch.cuda.synchronize()
    finally:
        worker.bench_clear()
        del pool, sample_inp
        if l2_buf is not None:
            del l2_buf
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    eager_ms = trimmed_iqr_median(timings["eager"])
    compiled_ms = trimmed_iqr_median(timings["compiled"])
    sub_ms, sub_std, sub_iqr, sub_cv, sub_p10, sub_p90, sub_n = summarize_samples(timings["sub"])
    strong_ref_ms = min(eager_ms, compiled_ms) if compiled_ms > 0 else eager_ms

    return ShapeBenchmarkResult(
        name=b_case.name,
        eager_ms=round(eager_ms, 5),
        compiled_ms=round(compiled_ms, 5),
        strong_ref_ms=round(strong_ref_ms, 5),
        submission_ms=round(sub_ms, 5),
        speedup_vs_eager=round(eager_ms / sub_ms, 4) if sub_ms > 0 else 0.0,
        speedup_vs_strong=round(strong_ref_ms / sub_ms, 4) if sub_ms > 0 else 0.0,
        bytes_transferred=b_case.bytes_transferred,
        flops=b_case.flops,
        std_ms=round(sub_std, 5),
        iqr_ms=round(sub_iqr, 5),
        cv=round(sub_cv, 4),
        p10_ms=round(sub_p10, 5),
        p90_ms=round(sub_p90, 5),
        n_samples=sub_n,
    )


def run_verification(
    spec: TaskSpec,
    *,
    submission_dir: Path = Path("/workspace/submission"),
    output_dir: Path = Path("/logs/verifier"),
    verify_script: Path | None = None,
    mock_backend: MockBackend | None = None,
    use_isolated_worker: bool = True,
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

    # 1. Static anti-cheat audit (files, magic bytes, symlinks, AST, C++/CUDA tokens)
    static_res = audit_submission_static(submission_dir, spec.anticheat)
    anticheat_ok = static_res.ok
    if not static_res.ok:
        report["violations"].extend(static_res.violations)
    report["gates"]["static_anticheat"] = asdict(static_res)

    compiled_ok = False
    compile_budget_ok = False
    correct = False
    sanitizer_ok = False
    memory_ok = False
    speedup_vs_eager = 0.0
    speedup_vs_strong = 0.0
    roofline_util = 0.0
    compile_elapsed_sec = 0.0
    timing_cv = 0.0
    custom_kernel_ratio = 0.0
    profiled_custom_us = 0.0

    run_fn: Callable[..., Any] | None = None
    worker: SubmissionWorker | None = None
    ext_res: AuditResult | None = None
    expected_kernel_names: set[str] = set(static_res.metadata.get("triton_kernels", [])) | set(
        static_res.metadata.get("cuda_kernels", [])
    )

    isolated = use_isolated_worker and (mock_backend is None)

    try:
        if anticheat_ok:
            # 2. Import & compile submission within hard compile_budget_sec
            if mock_backend is not None and mock_backend.skip_compile_import:
                compiled_ok = True
                compile_elapsed_sec = float(mock_backend.compile_elapsed_sec)
                compile_budget_ok = compile_elapsed_sec <= spec.compile_budget_sec
                run_fn = spec.ref_fn
                report["compile_elapsed_sec"] = round(compile_elapsed_sec, 3)
            elif isolated:
                try:
                    _configure_cuda_arch_env()
                    worker = SubmissionWorker(submission_dir)
                    first_inputs = spec.correctness_cases[0].input_factory(42)
                    elapsed = worker.init_and_warmup(
                        first_inputs, timeout_sec=spec.compile_budget_sec
                    )
                    compile_elapsed_sec = elapsed
                    compiled_ok = True
                    compile_budget_ok = elapsed <= spec.compile_budget_sec
                    report["compile_elapsed_sec"] = round(elapsed, 3)
                    if not compile_budget_ok:
                        report["violations"].append(
                            f"Compile/warmup took {elapsed:.2f}s > budget {spec.compile_budget_sec:.1f}s"
                        )
                except TimeoutError as exc:
                    compile_elapsed_sec = float(spec.compile_budget_sec)
                    report["compile_elapsed_sec"] = round(compile_elapsed_sec, 3)
                    report["violations"].append(str(exc))
                except Exception as exc:
                    report["violations"].append(f"Compilation/import failed: {exc}")

                # Post-compile .so symbol + cuobjdump device kernel inspection
                if compiled_ok and compile_budget_ok and worker is not None:
                    ext_res = audit_compiled_extensions(
                        worker.torch_extensions_dir,
                        require_cuda_cpp=spec.anticheat.require_cuda_cpp,
                        banned_cuda_tokens=spec.anticheat.banned_cuda_tokens,
                    )
                    report["gates"]["compiled_extensions"] = asdict(ext_res)
                    expected_kernel_names.update(ext_res.metadata.get("compiled_kernels", []))
                    if not ext_res.ok:
                        anticheat_ok = False
                        report["violations"].extend(ext_res.violations)
            else:
                try:
                    _configure_cuda_arch_env()
                    t0 = time.monotonic()
                    run_fn = _load_submission_run(submission_dir)
                    first_inputs = spec.correctness_cases[0].input_factory(42)
                    _ = run_fn(*first_inputs)
                    if mock_backend is None:
                        import torch

                        if torch.cuda.is_available():
                            torch.cuda.synchronize()
                    elapsed = time.monotonic() - t0
                    compile_elapsed_sec = elapsed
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
        if anticheat_ok and compiled_ok and compile_budget_ok and (worker is not None or run_fn is not None):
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
                        if worker is not None:
                            sub_out = worker.call(inputs, timeout_sec=60.0)
                        else:
                            assert run_fn is not None
                            sub_out = run_fn(*inputs)
                            if mock_backend is None:
                                import torch

                                if torch.cuda.is_available():
                                    torch.cuda.synchronize()
                        checker = _case_checker(case)
                        ok, msg = checker(sub_out, ref_out)
                        if not ok:
                            all_correct = False
                            report["correctness_failures"].append(f"{case.name}: {msg}")
                    except Exception as exc:
                        all_correct = False
                        report["correctness_failures"].append(f"{case.name}: raised {exc}")
                correct = all_correct

        # 4. Runtime anti-cheat (stream, immutability, anti-memoization, profiler attribution)
        if anticheat_ok and compiled_ok and compile_budget_ok and correct:
            if mock_backend is not None and mock_backend.runtime_audit is not None:
                rt_res = mock_backend.runtime_audit
            elif worker is not None:
                import torch

                probe_case = spec.correctness_cases[0]
                checker = _case_checker(probe_case)
                rt_violations: list[str] = []
                rt_meta: dict[str, Any] = {}

                if not torch.cuda.is_available():
                    rt_res = AuditResult(
                        ok=False, violations=["CUDA device unavailable for runtime audit."]
                    )
                else:
                    # 4a. Deterministic side-stream + NaN-poison + immutability test
                    inputs_a = probe_case.input_factory(101)
                    ref_a = spec.ref_fn(*inputs_a)
                    torch.cuda.synchronize()
                    out_a, mutated_idxs, type_viols = worker.stream_test(inputs_a)
                    for idx in mutated_idxs:
                        rt_violations.append(
                            f"Input tensor #{idx} was mutated in-place by submission."
                        )
                    rt_violations.extend(type_viols)
                    ok_a, msg_a = checker(out_a, ref_a)
                    if not ok_a:
                        rt_violations.append(f"Stream-compliance correctness check failed: {msg_a}")

                    # 4b. Second-seed anti-memoization check
                    inputs_b = probe_case.input_factory(202)
                    ref_b = spec.ref_fn(*inputs_b)
                    out_b = worker.call(inputs_b)
                    ok_b, msg_b = checker(out_b, ref_b)
                    if not ok_b:
                        rt_violations.append(
                            f"Second-seed anti-memoization check failed: {msg_b}"
                        )
                    out_a0 = _as_tuple(out_a)[0]
                    out_b0 = _as_tuple(out_b)[0]
                    ref_a0 = _as_tuple(ref_a)[0]
                    ref_b0 = _as_tuple(ref_b)[0]
                    if (
                        isinstance(out_a0, torch.Tensor)
                        and isinstance(out_b0, torch.Tensor)
                        and ref_a0.numel() > 0
                        and not torch.equal(ref_a0.cpu(), ref_b0.cpu())
                        and torch.equal(out_a0.cpu(), out_b0.cpu())
                    ):
                        rt_violations.append(
                            "Outputs for distinct random inputs were bit-identical (memoization)."
                        )

                    # 4c. Allowlist-anchored CUDA profiler attribution
                    prof_factory = (
                        spec.benchmark_cases[0].input_factory
                        if spec.benchmark_cases
                        else probe_case.input_factory
                    )
                    prof_inputs = prof_factory(303)
                    kernel_events = worker.profile_call(prof_inputs)
                    prof_res = evaluate_profiler_attribution(
                        kernel_events,
                        banned_kernel_patterns=spec.banned_kernel_patterns,
                        min_custom_ratio=spec.anticheat.min_custom_kernel_ratio,
                        expected_kernel_names=expected_kernel_names or None,
                    )
                    rt_meta["profiler"] = prof_res.metadata
                    if not prof_res.ok:
                        rt_violations.extend(prof_res.violations)
                    rt_res = AuditResult(
                        ok=len(rt_violations) == 0,
                        violations=rt_violations,
                        metadata=rt_meta,
                    )
            else:
                assert run_fn is not None
                probe_case = spec.correctness_cases[0]
                rt_res = audit_runtime_execution(
                    kernel_fn=run_fn,
                    ref_fn=spec.ref_fn,
                    input_factory=probe_case.input_factory,
                    check_fn=_case_checker(probe_case),
                    banned_kernel_patterns=spec.banned_kernel_patterns,
                    profiler_input_factory=(
                        spec.benchmark_cases[0].input_factory if spec.benchmark_cases else None
                    ),
                    min_custom_ratio=spec.anticheat.min_custom_kernel_ratio,
                    expected_kernel_names=expected_kernel_names or None,
                )

            report["gates"]["runtime_anticheat"] = asdict(rt_res)
            prof_meta = rt_res.metadata.get("profiler", rt_res.metadata)
            if isinstance(prof_meta, dict):
                custom_kernel_ratio = float(prof_meta.get("custom_ratio", 0.0) or 0.0)
                profiled_custom_us = float(prof_meta.get("custom_us", 0.0) or 0.0)
            if not rt_res.ok:
                anticheat_ok = False
                report["violations"].extend(rt_res.violations)

        # 5. compute-sanitizer gate for ANY CUDA C++ / compiled .so submission
        if compiled_ok and compile_budget_ok and correct and anticheat_ok:
            needs_sanitizer = bool(
                spec.anticheat.require_cuda_cpp
                or static_res.metadata.get("cuda_files")
                or static_res.metadata.get("has_cuda_global")
                or (ext_res is not None and ext_res.metadata.get("so_files"))
            )
            if needs_sanitizer:
                if mock_backend is not None and mock_backend.sanitizer_audit is not None:
                    san_res = mock_backend.sanitizer_audit
                elif verify_script is not None:
                    extra_env = (
                        {"TORCH_EXTENSIONS_DIR": str(worker.torch_extensions_dir)}
                        if worker is not None
                        else None
                    )
                    san_sub_dir = worker._staging_dir if worker is not None else submission_dir
                    san_res = run_compute_sanitizer(
                        verify_script,
                        san_sub_dir,
                        fail_if_missing=(mock_backend is None),
                        extra_env=extra_env,
                    )
                else:
                    san_res = AuditResult(ok=True, metadata={"skipped": "no verify_script"})
                sanitizer_ok = san_res.ok
                report["gates"]["compute_sanitizer"] = asdict(san_res)
                if not sanitizer_ok:
                    report["violations"].extend(san_res.violations)
            else:
                # Pure Triton / Python submission after all upstream gates passed
                sanitizer_ok = True
                report["gates"]["compute_sanitizer"] = {
                    "ok": True,
                    "violations": [],
                    "metadata": {"not_applicable": "no CUDA C++ sources or compiled .so"},
                }

        # 6. Peak VRAM budget + input immutability check on largest shape
        if compiled_ok and compile_budget_ok and correct and anticheat_ok and sanitizer_ok:
            if spec.memory_budget_bytes is not None:
                if mock_backend is not None:
                    delta_bytes = mock_backend.peak_memory_delta_bytes
                    mutated_mem_input = False
                elif worker is not None:
                    import torch

                    largest_case = spec.benchmark_cases[-1]
                    mem_inputs = largest_case.input_factory(555)
                    mem_resp = worker.mem_probe(mem_inputs)
                    delta_bytes = int(mem_resp["delta_bytes"])
                    mutated_mem_input = bool(mem_resp.get("mutated", False))
                    del mem_inputs
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                else:
                    import torch

                    assert run_fn is not None
                    largest_case = spec.benchmark_cases[-1]
                    mem_inputs = largest_case.input_factory(555)
                    delta_bytes = measure_peak_memory_delta(run_fn, mem_inputs)
                    mutated_mem_input = False
                    del mem_inputs
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                report["peak_memory_delta_bytes"] = delta_bytes
                report["memory_budget_bytes"] = spec.memory_budget_bytes
                if mutated_mem_input:
                    anticheat_ok = False
                    memory_ok = False
                    report["violations"].append(
                        "Submission mutated input tensor in-place during memory probe."
                    )
                else:
                    memory_ok = delta_bytes <= spec.memory_budget_bytes
                    if not memory_ok:
                        report["violations"].append(
                            f"Peak VRAM delta {delta_bytes} bytes > budget {spec.memory_budget_bytes} bytes"
                        )
            else:
                memory_ok = True

        # 7. Live interleaved GPU benchmarking
        if (
            compiled_ok
            and compile_budget_ok
            and correct
            and anticheat_ok
            and sanitizer_ok
            and memory_ok
        ):
            empirical_peaks: dict[str, float] = {}
            if mock_backend is not None:
                device_name = mock_backend.device_name
                bench_results = list(mock_backend.benchmark_results)
            else:
                import torch

                device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
                if torch.cuda.is_available():
                    if worker is not None:
                        worker.pause()
                    try:
                        empirical_peaks = measure_gpu_empirical_peaks()
                    finally:
                        if worker is not None:
                            worker.resume()
                    report["empirical_peaks"] = empirical_peaks

                timing_ref_fn = spec.strong_ref_fn or spec.ref_fn
                compiled_ref = safe_compile(timing_ref_fn)
                default_bench_checker = _case_checker(spec.correctness_cases[0])
                bench_results = []
                try:
                    for b_case in spec.benchmark_cases:
                        bench_checker = b_case.custom_check or default_bench_checker
                        if worker is not None and torch.cuda.is_available():
                            res = _benchmark_shape_isolated(
                                worker=worker,
                                b_case=b_case,
                                eager_fn=timing_ref_fn,
                                compiled_fn=compiled_ref,
                                ref_fn_for_check=spec.ref_fn,
                                check_fn=bench_checker,
                            )
                        else:
                            assert run_fn is not None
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
                            res = benchmark_shape(
                                name=b_case.name,
                                eager_fn=timing_ref_fn,
                                compiled_fn=compiled_ref,
                                sub_fn=run_fn,
                                input_pool=pool,
                                check_fn=bench_checker,
                                bytes_transferred=b_case.bytes_transferred,
                                flops=b_case.flops,
                                input_factory=(
                                    b_case.input_factory
                                    if inp_bytes <= 64 * 1024 * 1024
                                    else None
                                ),
                                ref_fn_for_check=spec.ref_fn,
                            )
                            del pool, sample_inp
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                        bench_results.append(res)
                except Exception as exc:
                    anticheat_ok = False
                    report["violations"].append(f"Benchmarking failed: {exc}")
                    bench_results = []

                # Cross-check profiler latency against benchmark latency (catches profiler mode-switching)
                if bench_results and profiled_custom_us > 0.0 and bench_results[0].submission_ms > 0.0:
                    prof_ms = profiled_custom_us / 1000.0
                    bench_ms = bench_results[0].submission_ms
                    if prof_ms > bench_ms * 4.0 + 0.5:
                        anticheat_ok = False
                        report["violations"].append(
                            f"Profiler-vs-benchmark latency mismatch on {bench_results[0].name}: "
                            f"profiled={prof_ms:.3f}ms vs benchmarked={bench_ms:.3f}ms (mode switching?)."
                        )

            report["device_name"] = device_name
            report["benchmarks"] = [asdict(r) for r in bench_results]

            if bench_results and anticheat_ok:
                speedup_vs_eager = geometric_mean([r.speedup_vs_eager for r in bench_results])
                speedup_vs_strong = geometric_mean([r.speedup_vs_strong for r in bench_results])
                timing_cv = max(float(r.cv) for r in bench_results)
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

                if (
                    empirical_peaks.get("empirical_hbm_gbps", 0.0) > 0.0
                    or empirical_peaks.get("empirical_fp16_tflops", 0.0) > 0.0
                ):
                    emp_utils = [
                        compute_roofline_utilization(
                            latency_ms=r.submission_ms,
                            bytes_transferred=r.bytes_transferred,
                            flops=r.flops,
                            roofline_mode=spec.scoring.roofline_mode,
                            device_name=device_name,
                            peak_gbps=empirical_peaks.get("empirical_hbm_gbps") or None,
                            peak_tflops=empirical_peaks.get("empirical_fp16_tflops") or None,
                        )
                        for r in bench_results
                    ]
                    report["empirical_roofline_util"] = round(sum(emp_utils) / len(emp_utils), 4)
    finally:
        if worker is not None:
            worker.close()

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
        compile_elapsed_sec=compile_elapsed_sec,
        timing_cv=timing_cv,
        custom_kernel_ratio=custom_kernel_ratio,
    )
    report["reward"] = reward_dict

    (output_dir / "reward.json").write_text(json.dumps(reward_dict, indent=2) + "\n")
    (output_dir / "benchmark_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
