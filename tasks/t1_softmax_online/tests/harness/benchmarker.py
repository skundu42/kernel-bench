"""Hardware-fair GPU benchmarker with L2 cache flush, interleaved rounds, and rotating inputs."""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from typing import Any, Callable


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


def trimmed_iqr_median(samples: list[float], trim_frac: float = 0.1) -> float:
    """Compute median after dropping top/bottom trim_frac outliers."""
    if not samples:
        return 0.0
    ordered = sorted(float(s) for s in samples if math.isfinite(s) and s > 0.0)
    if not ordered:
        return 0.0
    n = len(ordered)
    k = int(n * trim_frac)
    core = ordered[k : n - k] if n - 2 * k >= 1 else ordered
    return float(statistics.median(core))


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


def measure_peak_memory_delta(fn: Callable[..., Any], inputs: tuple[Any, ...]) -> int:
    """Measure peak additional CUDA bytes allocated by executing fn(*inputs)."""
    import torch

    if not torch.cuda.is_available():
        return 0
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    _ = fn(*inputs)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    return max(0, int(peak - baseline))


def _allocate_l2_flush_buffer(preferred_bytes: int = 256 * 1024 * 1024):
    import torch

    try:
        free_bytes, _ = torch.cuda.mem_get_info()
        target_bytes = min(preferred_bytes, max(32 * 1024 * 1024, int(free_bytes * 0.15)))
    except Exception:
        target_bytes = 64 * 1024 * 1024
    return torch.empty(target_bytes // 4, dtype=torch.int32, device="cuda")


def _spot_check_no_timing_cache(
    *,
    sub_fn: Callable[..., Any],
    ref_fn: Callable[..., Any],
    inputs: tuple[Any, ...],
    check_fn: Callable[[Any, Any], tuple[bool, str]],
) -> None:
    """Mutate a fresh tensor input slightly to verify submission doesn't return cached outputs."""
    import torch

    mutated: list[Any] = []
    did_mutate = False
    for item in inputs:
        if (
            not did_mutate
            and isinstance(item, torch.Tensor)
            and item.is_floating_point()
            and item.numel() > 0
        ):
            cloned = item.clone()
            with torch.no_grad():
                cloned.view(-1)[0] = cloned.view(-1)[0] + 0.375
            mutated.append(cloned)
            did_mutate = True
        else:
            mutated.append(item)
    if not did_mutate:
        return

    ref_out = ref_fn(*mutated)
    sub_out = sub_fn(*mutated)
    torch.cuda.synchronize()
    ok, msg = check_fn(sub_out, ref_out)
    if not ok:
        raise RuntimeError(f"Post-timing mutated-input check failed (cached output?): {msg}")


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
    rounds: int = 5,
    min_round_ms: float = 60.0,
    min_reps: int = 8,
    max_reps: int = 80,
    flush_l2: bool = True,
) -> ShapeBenchmarkResult:
    """Benchmark eager, compiled, and submission kernels with L2 flush & interleaved rounds."""
    import torch

    if not input_pool:
        raise ValueError("input_pool must contain at least one input tuple.")

    l2_buf = _allocate_l2_flush_buffer() if flush_l2 else None

    # Warmup all 3 implementations across pool entries
    for i in range(warmup):
        inp = input_pool[i % len(input_pool)]
        _ = eager_fn(*inp)
        _ = compiled_fn(*inp)
        _ = sub_fn(*inp)
    torch.cuda.synchronize()

    # Estimate single-call latency of strong baseline to calibrate reps/round
    probe_start = torch.cuda.Event(enable_timing=True)
    probe_end = torch.cuda.Event(enable_timing=True)
    probe_start.record()
    for i in range(4):
        _ = compiled_fn(*input_pool[i % len(input_pool)])
    probe_end.record()
    torch.cuda.synchronize()
    est_ms = max(0.02, probe_start.elapsed_time(probe_end) / 4.0)
    reps_per_round = max(min_reps, min(max_reps, int(math.ceil(min_round_ms / est_ms))))

    timings: dict[str, list[float]] = {"eager": [], "compiled": [], "sub": []}
    order = [("eager", eager_fn), ("compiled", compiled_fn), ("sub", sub_fn)]

    for r in range(rounds):
        # Rotate implementation order each round to cancel systematic thermal drift
        rotated = order[r % 3 :] + order[: r % 3]
        for label, fn in rotated:
            for rep in range(reps_per_round):
                inp = input_pool[(r * reps_per_round + rep) % len(input_pool)]
                if l2_buf is not None:
                    l2_buf.zero_()
                start_evt = torch.cuda.Event(enable_timing=True)
                end_evt = torch.cuda.Event(enable_timing=True)
                start_evt.record()
                _ = fn(*inp)
                end_evt.record()
                torch.cuda.synchronize()
                timings[label].append(float(start_evt.elapsed_time(end_evt)))

    eager_ms = trimmed_iqr_median(timings["eager"])
    compiled_ms = trimmed_iqr_median(timings["compiled"])
    sub_ms = trimmed_iqr_median(timings["sub"])
    strong_ref_ms = min(eager_ms, compiled_ms) if compiled_ms > 0 else eager_ms

    _spot_check_no_timing_cache(
        sub_fn=sub_fn,
        ref_fn=eager_fn,
        inputs=input_pool[0],
        check_fn=check_fn,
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
    )
