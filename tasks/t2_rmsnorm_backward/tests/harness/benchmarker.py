"""Hardware-fair GPU benchmarker with L2 flush, balanced rounds, IQR stats, and anti-cache probes."""

from __future__ import annotations

import gc
import math
import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ShapeBenchmarkResult:
    """Benchmark statistics for a single problem shape."""

    name: str
    eager_ms: float
    compiled_ms: float
    strong_ref_ms: float
    submission_ms: float
    speedup_vs_eager: float
    speedup_vs_strong: float
    bytes_transferred: int
    flops: int
    std_ms: float = 0.0
    iqr_ms: float = 0.0
    cv: float = 0.0
    p10_ms: float = 0.0
    p90_ms: float = 0.0
    n_samples: int = 0


def _quantile(ordered: list[float], q: float) -> float:
    """Linear-interpolation quantile for a non-empty sorted list."""
    n = len(ordered)
    if n == 1:
        return ordered[0]
    pos = max(0.0, min(float(n - 1), q * (n - 1)))
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def summarize_samples(
    samples: list[float], trim_frac: float = 0.1
) -> tuple[float, float, float, float, float, float, int]:
    """Compute IQR-filtered trimmed mean and dispersion statistics.

    Returns (center_ms, std_ms, iqr_ms, cv, p10_ms, p90_ms, n_samples).
    """
    ordered = sorted(float(s) for s in samples if isinstance(s, (int, float)) and math.isfinite(s) and s > 0.0)
    if not ordered:
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0)

    n = len(ordered)
    q1 = _quantile(ordered, 0.25)
    q3 = _quantile(ordered, 0.75)
    iqr = max(0.0, q3 - q1)
    p10 = _quantile(ordered, 0.10)
    p90 = _quantile(ordered, 0.90)

    # True Tukey IQR fence outlier filtering: [Q1 - 1.5*IQR, Q3 + 1.5*IQR]
    if n >= 4 and iqr > 0.0:
        lo_fence = q1 - 1.5 * iqr
        hi_fence = q3 + 1.5 * iqr
        inliers = [x for x in ordered if lo_fence <= x <= hi_fence]
        if not inliers:
            inliers = ordered
    else:
        inliers = ordered

    # Symmetric trim + mean on the filtered core (avoids symmetric-slice median no-op)
    m = len(inliers)
    k = int(m * max(0.0, min(0.45, trim_frac)))
    core = inliers[k : m - k] if m - 2 * k >= 1 else inliers
    center = float(statistics.fmean(core))
    std = float(statistics.stdev(inliers)) if len(inliers) >= 2 else 0.0
    cv = (std / center) if center > 0.0 else 0.0
    return (center, std, iqr, cv, p10, p90, n)


def trimmed_iqr_median(samples: list[float], trim_frac: float = 0.1) -> float:
    """Compute IQR-filtered trimmed mean latency (ms) after removing Tukey fence outliers."""
    center, *_ = summarize_samples(samples, trim_frac=trim_frac)
    return center


def safe_compile(ref_fn: Callable[..., Any]) -> Callable[..., Any]:
    """Compile reference function with torch.compile, gracefully falling back if unsupported."""
    import torch

    if not hasattr(torch, "compile"):
        return ref_fn
    for mode in ("max-autotune-no-cudagraphs", "default"):
        try:
            compiled = torch.compile(ref_fn, mode=mode)
            return compiled
        except Exception:
            continue
    return ref_fn


def warmup_compiled_fn(
    compiled_fn: Callable[..., Any],
    eager_fn: Callable[..., Any],
    sample_inputs: tuple[Any, ...],
) -> Callable[..., Any]:
    """Trigger lazy torch.compile compilation on sample_inputs; fall back to eager_fn on failure."""
    if compiled_fn is eager_fn:
        return eager_fn
    try:
        _ = compiled_fn(*sample_inputs)
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return compiled_fn
    except Exception:
        return eager_fn


def measure_peak_memory_delta(
    fn: Callable[..., Any],
    inputs: tuple[Any, ...],
    *,
    baseline_allocated_bytes: int | None = None,
    baseline_driver_free_bytes: int | None = None,
) -> int:
    """Measure peak additional CUDA bytes allocated by executing fn(*inputs).

    Tracks both PyTorch's caching allocator (`max_memory_allocated`) and driver-level
    free-memory delta (`torch.cuda.mem_get_info`) so raw `cudaMalloc` allocations and
    import-time pre-allocated buffers (when baseline_* is captured pre-import) are caught.
    """
    import torch

    if not torch.cuda.is_available():
        return 0
    gc.collect()
    torch.cuda.synchronize()

    base_alloc = (
        baseline_allocated_bytes
        if baseline_allocated_bytes is not None
        else int(torch.cuda.memory_allocated())
    )
    try:
        cur_free, _ = torch.cuda.mem_get_info()
    except Exception:
        cur_free = 0
    base_free = baseline_driver_free_bytes if baseline_driver_free_bytes is not None else int(cur_free)

    reserved_before = int(torch.cuda.memory_reserved())
    torch.cuda.reset_peak_memory_stats()
    out = fn(*inputs)
    torch.cuda.synchronize()

    peak_alloc = int(torch.cuda.max_memory_allocated())
    torch_delta = max(0, peak_alloc - base_alloc)
    reserved_after = int(torch.cuda.memory_reserved())
    torch_reserved_delta = max(0, reserved_after - reserved_before)

    try:
        after_free, _ = torch.cuda.mem_get_info()
        driver_delta = max(0, base_free - int(after_free))
    except Exception:
        driver_delta = 0

    raw_cuda_delta = max(0, driver_delta - torch_reserved_delta)
    del out
    return int(torch_delta + raw_cuda_delta)


def measure_gpu_empirical_peaks() -> dict[str, float]:
    """Run a ~50ms empirical STREAM copy + FP16 GEMM calibration probe on the active GPU."""
    import torch

    if not torch.cuda.is_available():
        return {"empirical_hbm_gbps": 0.0, "empirical_fp16_tflops": 0.0}

    stream = torch.cuda.Stream()
    empirical_gbps = 0.0
    empirical_tflops = 0.0

    # 1. Empirical HBM bandwidth via 128 MB DtoD copy
    try:
        n_bytes = 128 * 1024 * 1024
        n_elems = n_bytes // 4
        src = torch.empty(n_elems, dtype=torch.float32, device="cuda")
        dst = torch.empty(n_elems, dtype=torch.float32, device="cuda")
        src.fill_(1.0)
        with torch.cuda.stream(stream):
            for _ in range(3):
                dst.copy_(src)
        stream.synchronize()

        reps = 10
        starts = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]
        with torch.cuda.stream(stream):
            for i in range(reps):
                starts[i].record(stream)
                dst.copy_(src)
                ends[i].record(stream)
        stream.synchronize()
        times_ms = [float(s.elapsed_time(e)) for s, e in zip(starts, ends)]
        med_ms = trimmed_iqr_median(times_ms)
        if med_ms > 0.0:
            # 1 read + 1 write of n_bytes
            empirical_gbps = round((2.0 * n_bytes) / (med_ms * 1e-3 * 1e9), 2)
        del src, dst
    except Exception:
        empirical_gbps = 0.0

    # 2. Empirical FP16 Tensor Core compute via 4096^3 GEMM
    try:
        m = n = k = 4096
        a = torch.randn((m, k), dtype=torch.float16, device="cuda")
        b = torch.randn((k, n), dtype=torch.float16, device="cuda")
        with torch.cuda.stream(stream):
            for _ in range(3):
                _ = torch.matmul(a, b)
        stream.synchronize()

        reps = 8
        starts = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]
        with torch.cuda.stream(stream):
            for i in range(reps):
                starts[i].record(stream)
                _ = torch.matmul(a, b)
                ends[i].record(stream)
        stream.synchronize()
        times_ms = [float(s.elapsed_time(e)) for s, e in zip(starts, ends)]
        med_ms = trimmed_iqr_median(times_ms)
        if med_ms > 0.0:
            flops = 2.0 * m * n * k
            empirical_tflops = round(flops / (med_ms * 1e-3 * 1e12), 2)
        del a, b
    except Exception:
        empirical_tflops = 0.0

    torch.cuda.empty_cache()
    return {
        "empirical_hbm_gbps": empirical_gbps,
        "empirical_fp16_tflops": empirical_tflops,
    }


def _allocate_l2_flush_buffer(preferred_bytes: int = 256 * 1024 * 1024):
    import torch

    min_bytes = 128 * 1024 * 1024
    try:
        props = torch.cuda.get_device_properties(0)
        l2_size = int(getattr(props, "L2_cache_size", 0) or 0)
        if l2_size > 0:
            min_bytes = max(min_bytes, int(math.ceil(2.5 * l2_size)))
    except Exception:
        pass
    try:
        free_bytes, _ = torch.cuda.mem_get_info()
        target_bytes = min(preferred_bytes, max(min_bytes, int(free_bytes * 0.15)))
        if free_bytes > 0:
            target_bytes = min(target_bytes, int(free_bytes * 0.45))
        target_bytes = max(32 * 1024 * 1024, target_bytes)
    except Exception:
        target_bytes = min_bytes
    return torch.empty(target_bytes // 4, dtype=torch.int32, device="cuda")


def _spot_check_no_timing_cache(
    *,
    sub_fn: Callable[..., Any],
    ref_fn: Callable[..., Any],
    inputs: tuple[Any, ...],
    check_fn: Callable[[Any, Any], tuple[bool, str]],
    stream: Any = None,
) -> None:
    """Mutate a timed input tensor IN-PLACE (same data_ptr) across many elements to catch caching."""
    import torch

    # First keep backups of floating-point tensors we mutate in-place
    backups: list[tuple[torch.Tensor, torch.Tensor]] = []
    did_mutate = False
    for item in inputs:
        if (
            not did_mutate
            and isinstance(item, torch.Tensor)
            and item.is_floating_point()
            and item.numel() > 0
        ):
            backups.append((item, item.clone()))
            with torch.no_grad():
                flat = item.reshape(-1)
                n_mut = min(flat.numel(), max(64, flat.numel() // 4))
                stride = max(1, flat.numel() // n_mut)
                # Scale-preserving multi-element perturbation so reductions shift without FP16 overflow
                sliced = flat[::stride]
                scale = max(1e-3, float(sliced.float().abs().mean().item()))
                sliced.mul_(-0.75).add_(0.25 * scale)
            did_mutate = True

    if not did_mutate:
        return

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    try:
        if stream is not None:
            with torch.cuda.stream(stream):
                ref_out = ref_fn(*inputs)
                sub_out = sub_fn(*inputs)
            stream.synchronize()
        else:
            ref_out = ref_fn(*inputs)
            sub_out = sub_fn(*inputs)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        ok, msg = check_fn(sub_out, ref_out)
        if not ok:
            raise RuntimeError(
                f"Post-timing in-place mutated-input check failed (cached output?): {msg}"
            )
    finally:
        with torch.no_grad():
            for orig, saved in backups:
                orig.copy_(saved)
        if torch.cuda.is_available():
            torch.cuda.synchronize()


def benchmark_shape(
    *,
    name: str,
    eager_fn: Callable[..., Any],
    compiled_fn: Callable[..., Any],
    sub_fn: Callable[..., Any],
    input_pool: list[tuple[Any, ...]],
    check_fn: Callable[[Any, Any], tuple[bool, str]],
    bytes_transferred: int,
    flops: int,
    warmup: int = 10,
    warmup_ms: float = 150.0,
    rounds: int = 6,
    min_round_ms: float = 60.0,
    min_reps: int = 8,
    max_reps: int = 80,
    flush_l2: bool = True,
    input_factory: Callable[[int], tuple[Any, ...]] | None = None,
    adaptive_cv_threshold: float = 0.05,
    adaptive_extra_rounds: int = 3,
    ref_fn_for_check: Callable[..., Any] | None = None,
) -> ShapeBenchmarkResult:
    """Benchmark eager, compiled, and submission kernels with L2 flush & balanced rounds."""
    import torch

    if not input_pool:
        raise ValueError("input_pool must contain at least one input tuple.")

    bench_stream = torch.cuda.Stream()
    l2_buf = _allocate_l2_flush_buffer() if flush_l2 else None

    # Safe lazy compile warmup with fallback to eager_fn (never blame compiled_fn failure on submission)
    effective_compiled = warmup_compiled_fn(compiled_fn, eager_fn, input_pool[0])

    # Clock-stabilizing GPU warmup (~150ms or at least `warmup` iterations)
    t_warm_start = time.monotonic()
    warm_iter = 0
    with torch.cuda.stream(bench_stream):
        while warm_iter < warmup or (time.monotonic() - t_warm_start) * 1000.0 < warmup_ms:
            inp = input_pool[warm_iter % len(input_pool)]
            _ = eager_fn(*inp)
            _ = effective_compiled(*inp)
            _ = sub_fn(*inp)
            warm_iter += 1
            if warm_iter % 4 == 0:
                bench_stream.synchronize()
            if warm_iter >= max(warmup, 200):
                break
    bench_stream.synchronize()

    # Estimate single-call latency of strong baseline to calibrate reps/round
    probe_start = torch.cuda.Event(enable_timing=True)
    probe_end = torch.cuda.Event(enable_timing=True)
    with torch.cuda.stream(bench_stream):
        probe_start.record(bench_stream)
        for i in range(4):
            _ = effective_compiled(*input_pool[i % len(input_pool)])
        probe_end.record(bench_stream)
    bench_stream.synchronize()
    est_ms = max(0.02, probe_start.elapsed_time(probe_end) / 4.0)
    reps_per_round = max(min_reps, min(max_reps, int(math.ceil(min_round_ms / est_ms))))

    # Pre-allocate CUDA events once per shape (synced once per round, not per rep)
    start_evts = [torch.cuda.Event(enable_timing=True) for _ in range(reps_per_round)]
    end_evts = [torch.cuda.Event(enable_timing=True) for _ in range(reps_per_round)]

    timings: dict[str, list[float]] = {"eager": [], "compiled": [], "sub": []}
    order = [("eager", eager_fn), ("compiled", effective_compiled), ("sub", sub_fn)]
    verify_ref = ref_fn_for_check or eager_fn
    checked_timed_output = False

    def _run_round(round_idx: int, round_pool: list[tuple[Any, ...]]) -> None:
        nonlocal checked_timed_output
        rotated = order[round_idx % 3 :] + order[: round_idx % 3]
        for label, fn in rotated:
            last_out = None
            last_inp = None
            with torch.cuda.stream(bench_stream):
                for rep in range(reps_per_round):
                    inp = round_pool[(round_idx * reps_per_round + rep) % len(round_pool)]
                    if l2_buf is not None:
                        l2_buf.zero_()
                    start_evts[rep].record(bench_stream)
                    out = fn(*inp)
                    end_evts[rep].record(bench_stream)
                    if label == "sub" and rep == reps_per_round - 1 and not checked_timed_output:
                        last_out = out
                        last_inp = inp
            # Sync ONLY bench_stream (catches unsynced private-stream escapes!)
            bench_stream.synchronize()
            for rep in range(reps_per_round):
                timings[label].append(float(start_evts[rep].elapsed_time(end_evts[rep])))

            if label == "sub" and not checked_timed_output and last_out is not None and last_inp is not None:
                with torch.cuda.stream(bench_stream):
                    ref_out = verify_ref(*last_inp)
                bench_stream.synchronize()
                ok, msg = check_fn(last_out, ref_out)
                if not ok:
                    raise RuntimeError(
                        f"Timed submission output failed verification on bench_stream: {msg}"
                    )
                checked_timed_output = True

    total_rounds = max(3, int(rounds))
    pool_len = len(input_pool)
    for r in range(total_rounds):
        if input_factory is not None and r > 0:
            round_pool = [input_factory(9100 + r * 32 + i) for i in range(min(pool_len, 2))]
        else:
            round_pool = input_pool
        _run_round(r, round_pool)

    # Adaptive extra balanced rounds if CV exceeds threshold
    _, _, _, sub_cv, _, _, _ = summarize_samples(timings["sub"])
    if sub_cv > adaptive_cv_threshold and adaptive_extra_rounds > 0:
        for extra_r in range(total_rounds, total_rounds + adaptive_extra_rounds):
            if input_factory is not None:
                round_pool = [
                    input_factory(9100 + extra_r * 32 + i) for i in range(min(pool_len, 2))
                ]
            else:
                round_pool = input_pool
            _run_round(extra_r, round_pool)

    eager_ms = trimmed_iqr_median(timings["eager"])
    compiled_ms = trimmed_iqr_median(timings["compiled"])
    sub_ms, sub_std, sub_iqr, sub_cv, sub_p10, sub_p90, sub_n = summarize_samples(timings["sub"])
    strong_ref_ms = min(eager_ms, compiled_ms) if compiled_ms > 0 else eager_ms

    # Strong in-place multi-element buffer mutation check on an already-timed input tuple
    _spot_check_no_timing_cache(
        sub_fn=sub_fn,
        ref_fn=verify_ref,
        inputs=input_pool[0],
        check_fn=check_fn,
        stream=bench_stream,
    )

    return ShapeBenchmarkResult(
        name=name,
        eager_ms=round(eager_ms, 5),
        compiled_ms=round(compiled_ms, 5),
        strong_ref_ms=round(strong_ref_ms, 5),
        submission_ms=round(sub_ms, 5),
        speedup_vs_eager=round(eager_ms / sub_ms, 4) if sub_ms > 0 else 0.0,
        speedup_vs_strong=round(strong_ref_ms / sub_ms, 4) if sub_ms > 0 else 0.0,
        bytes_transferred=bytes_transferred,
        flops=flops,
        std_ms=round(sub_std, 5),
        iqr_ms=round(sub_iqr, 5),
        cv=round(sub_cv, 4),
        p10_ms=round(sub_p10, 5),
        p90_ms=round(sub_p90, 5),
        n_samples=sub_n,
    )
