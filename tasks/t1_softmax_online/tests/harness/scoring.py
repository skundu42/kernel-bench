"""Roofline-grounded, correctness-gated scoring for kernel-bench."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Sequence


@dataclass(frozen=True)
class TaskScoringConfig:
    """Per-task scoring calibration parameters."""

    tier: int
    strong_target: float
    roofline_mode: Literal["memory", "compute"]
    eager_floor: float = 0.5


# Approximate (HBM bandwidth GB/s, FP16/BF16 Tensor Core TFLOP/s) for common NVIDIA GPUs.
_GPU_PEAK_SPECS: dict[str, tuple[float, float]] = {
    "B200": (8000.0, 2250.0),
    "H200": (4800.0, 989.0),
    "H100": (3350.0, 989.0),
    "A100": (1935.0, 312.0),
    "L40S": (864.0, 362.0),
    "L40": (864.0, 181.0),
    "L4": (300.0, 121.0),
    "T4": (300.0, 65.0),
    "RTX 5090": (1792.0, 419.0),
    "RTX 4090": (1008.0, 165.0),
    "RTX PRO 6000": (1792.0, 500.0),
}


def device_peak_specs(device_name: str) -> tuple[float, float]:
    """Return (peak_hbm_gbps, peak_fp16_tflops) for a CUDA device name."""
    upper = device_name.upper()
    for key, specs in _GPU_PEAK_SPECS.items():
        if key in upper:
            return specs
    # Conservative fallback (A100-class)
    return (1935.0, 312.0)


def geometric_mean(values: Sequence[float]) -> float:
    """Compute geometric mean of positive numbers; returns 0.0 if empty or non-positive."""
    valid = [float(v) for v in values if v is not None and math.isfinite(v) and v > 0.0]
    if not valid:
        return 0.0
    log_sum = sum(math.log(v) for v in valid)
    return math.exp(log_sum / len(valid))


def compute_roofline_utilization(
    *,
    latency_ms: float,
    bytes_transferred: int,
    flops: int,
    roofline_mode: Literal["memory", "compute"],
    device_name: str,
) -> float:
    """Compute achieved fraction [0, 1] of hardware peak bandwidth or compute."""
    if latency_ms <= 0.0 or not math.isfinite(latency_ms):
        return 0.0
    sec = latency_ms * 1e-3
    peak_gbps, peak_tflops = device_peak_specs(device_name)
    if roofline_mode == "memory":
        achieved_gbps = (bytes_transferred / sec) / 1e9
        util = achieved_gbps / peak_gbps
    else:
        achieved_tflops = (flops / sec) / 1e12
        util = achieved_tflops / peak_tflops
    return max(0.0, min(1.0, util))


def _sanitize_positive(val: float) -> float:
    if not isinstance(val, (int, float)) or not math.isfinite(val) or val <= 0.0:
        return 0.0
    return float(val)


def compute_reward(
    *,
    compiled_ok: bool,
    anticheat_ok: bool,
    sanitizer_ok: bool,
    compile_budget_ok: bool,
    correct: bool,
    memory_ok: bool,
    speedup_vs_eager: float,
    speedup_vs_strong: float,
    roofline_util: float,
    config: TaskScoringConfig,
) -> dict[str, int | float]:
    """Compute Harbor-compatible reward dictionary with strict multi-gate enforcement.

    All returned values are strictly finite ints or floats so Harbor's
    `Verifier._parse_reward_json()` accepts them cleanly.
    """
    gates_passed = bool(
        compiled_ok
        and anticheat_ok
        and sanitizer_ok
        and compile_budget_ok
        and correct
        and memory_ok
    )

    if not gates_passed:
        return {
            "reward": 0.0,
            "compiled_ok": int(bool(compiled_ok)),
            "anticheat_ok": int(bool(anticheat_ok)),
            "sanitizer_ok": int(bool(sanitizer_ok)),
            "compile_budget_ok": int(bool(compile_budget_ok)),
            "correct": int(bool(correct)),
            "memory_ok": int(bool(memory_ok)),
            "speedup_vs_eager": 0.0,
            "speedup_vs_strong": 0.0,
            "roofline_util": 0.0,
            "fast_1": 0,
            "fast_1_5": 0,
            "fast_2": 0,
            "beats_strong": 0,
            "tier": int(config.tier),
        }

    s_eager = _sanitize_positive(speedup_vs_eager)
    s_strong = _sanitize_positive(speedup_vs_strong)
    util = max(0.0, min(1.0, _sanitize_positive(roofline_util)))

    floor = config.eager_floor
    target = max(1.01, float(config.strong_target))

    if s_strong <= floor:
        reward = 0.10
    elif s_strong <= 1.0:
        progress = math.log(s_strong / floor) / math.log(1.0 / floor)
        reward = 0.10 + 0.40 * progress
    else:
        progress = min(1.0, math.log(s_strong) / math.log(target))
        reward = 0.50 + 0.50 * progress

    reward = round(max(0.0, min(1.0, reward)), 6)

    return {
        "reward": reward,
        "compiled_ok": 1,
        "anticheat_ok": 1,
        "sanitizer_ok": 1,
        "compile_budget_ok": 1,
        "correct": 1,
        "memory_ok": 1,
        "speedup_vs_eager": round(s_eager, 4),
        "speedup_vs_strong": round(s_strong, 4),
        "roofline_util": round(util, 4),
        "fast_1": int(s_eager >= 1.0),
        "fast_1_5": int(s_eager >= 1.5),
        "fast_2": int(s_eager >= 2.0),
        "beats_strong": int(s_strong >= 1.0),
        "tier": int(config.tier),
    }
