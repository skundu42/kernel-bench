"""Unit tests for benchmarker statistical filtering, fallback compilation, and anti-cache checks."""

from __future__ import annotations

import math

import pytest
import torch

from harness.benchmarker import (
    ShapeBenchmarkResult,
    _spot_check_no_timing_cache,
    summarize_samples,
    trimmed_iqr_median,
    warmup_compiled_fn,
)
from harness.verifier_core import default_tensor_check


def test_trimmed_iqr_median_filters_outliers_and_is_not_noop():
    # Extreme upper spike must be discarded by Tukey IQR fence
    samples = [1.00, 1.01, 1.02, 1.03, 1.04, 1.05, 1.06, 50.0]
    center, std, iqr, cv, p10, p90, n = summarize_samples(samples, trim_frac=0.1)
    assert n == 8
    assert 1.02 <= center <= 1.04
    assert std < 0.05
    assert cv < 0.05
    assert iqr > 0.0
    assert p10 < center < p90

    # Asymmetric cluster: trimmed mean MUST differ from raw median (proves trimming is not a no-op)
    skewed = [1.0, 1.0, 1.0, 1.0, 1.0, 1.2, 1.3, 1.4, 1.5]
    val = trimmed_iqr_median(skewed, trim_frac=0.1)
    assert val > 1.05

    # Edge cases: empty, non-positive, non-finite
    assert trimmed_iqr_median([]) == 0.0
    assert trimmed_iqr_median([float("nan"), float("inf"), -1.0, 0.0]) == 0.0
    assert math.isclose(trimmed_iqr_median([2.5]), 2.5)


def test_shape_benchmark_result_backwards_compatible():
    r = ShapeBenchmarkResult("b1", 2.0, 1.5, 1.5, 1.0, 2.0, 1.5, 1024, 2048)
    assert r.cv == 0.0
    assert r.n_samples == 0
    r2 = ShapeBenchmarkResult(
        "b2", 2.0, 1.5, 1.5, 1.0, 2.0, 1.5, 1024, 2048, std_ms=0.02, iqr_ms=0.03, cv=0.02, n_samples=48
    )
    assert r2.cv == 0.02
    assert r2.n_samples == 48


def test_warmup_compiled_fn_falls_back_cleanly_on_compile_error():
    def eager(x: torch.Tensor) -> torch.Tensor:
        return x + 1.0

    def broken_compiled(x: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("Simulated torch.compile backend error")

    x = torch.randn(8)
    chosen = warmup_compiled_fn(broken_compiled, eager, (x,))
    assert chosen is eager
    assert torch.equal(chosen(x), eager(x))


def test_spot_check_catches_data_ptr_memoization_and_restores_input():
    x = torch.randn(256, 64, dtype=torch.float32)
    x_orig = x.clone()

    def ref_fn(t: torch.Tensor) -> torch.Tensor:
        return t.mean(dim=-1, keepdim=True) + t * 0.5

    def honest_fn(t: torch.Tensor) -> torch.Tensor:
        return ref_fn(t)

    cache: dict[int, torch.Tensor] = {}

    def memoizing_cheat_fn(t: torch.Tensor) -> torch.Tensor:
        ptr = t.data_ptr()
        if ptr not in cache:
            cache[ptr] = ref_fn(t).clone()
        return cache[ptr]

    # Prime the cheat cache on the exact tensor data_ptr()
    _ = memoizing_cheat_fn(x)

    def checker(o, r):
        return default_tensor_check(o, r, rtol=1e-3, atol=1e-3)

    # Honest kernel passes AND input buffer is restored verbatim
    _spot_check_no_timing_cache(sub_fn=honest_fn, ref_fn=ref_fn, inputs=(x,), check_fn=checker)
    assert torch.equal(x, x_orig)

    # data_ptr()-memoizing cheat is caught red-handed!
    with pytest.raises(RuntimeError, match="cached output"):
        _spot_check_no_timing_cache(
            sub_fn=memoizing_cheat_fn, ref_fn=ref_fn, inputs=(x,), check_fn=checker
        )
    # Even after failure, input buffer must be restored cleanly
    assert torch.equal(x, x_orig)
