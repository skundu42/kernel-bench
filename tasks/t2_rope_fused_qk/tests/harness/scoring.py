"""Roofline-grounded, correctness-gated scoring for kernel-bench."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class TaskScoringConfig:
    """Per-task scoring calibration parameters.

    Piecewise log reward curve anchored at:
      - speedup_vs_strong <= eager_floor -> 0.10
      - speedup_vs_strong == mid_ratio   -> 0.50
      - speedup_vs_strong >= strong_target -> 1.00
    """

    tier: int
    strong_target: float
    roofline_mode: Literal["memory", "compute"] = "memory"
    eager_floor: float = 0.5
    mid_ratio: float = 1.0

    def __post_init__(self) -> None:
        if not (0.0 < self.eager_floor < self.mid_ratio < self.strong_target):
            raise ValueError(
                "TaskScoringConfig requires 0 < eager_floor < mid_ratio < strong_target; "
                f"got eager_floor={self.eager_floor}, mid_ratio={self.mid_ratio}, "
                f"strong_target={self.strong_target}."
            )


# Ordered list of (SKU substring, (HBM bandwidth GB/s, FP16/BF16 Tensor Core FP32-accum TFLOP/s)).
# Specific SKUs MUST precede generic family prefixes so substring matching picks the exact SKU.
_GPU_PEAK_SPECS_ORDERED: tuple[tuple[str, tuple[float, float]], ...] = (
    ("GB200", (8000.0, 2250.0)),
    ("B200", (8000.0, 2250.0)),
    ("H200", (4800.0, 989.0)),
    ("H100 NVL", (3900.0, 835.0)),
    ("H100 PCIE", (2000.0, 756.0)),
    ("H100 SXM", (3350.0, 989.0)),
    ("H100", (3350.0, 989.0)),
    ("A100 SXM4 80GB", (2039.0, 312.0)),
    ("A100 80GB SXM", (2039.0, 312.0)),
    ("A100 PCIE 80GB", (1935.0, 312.0)),
    ("A100 80GB", (2039.0, 312.0)),
    ("A100 PCIE 40GB", (1555.0, 312.0)),
    ("A100 SXM4 40GB", (1555.0, 312.0)),
    ("A100 40GB", (1555.0, 312.0)),
    ("A100", (1935.0, 312.0)),
    ("A10G", (600.0, 125.0)),
    ("A10", (600.0, 125.0)),
    ("L40S", (864.0, 362.0)),
    ("L40", (864.0, 181.0)),
    ("L4", (300.0, 121.0)),
    ("T4", (300.0, 65.0)),
    ("V100", (900.0, 125.0)),
    ("RTX PRO 6000", (1792.0, 500.0)),
    ("RTX 6000 ADA", (960.0, 364.0)),
    ("RTX 5090", (1792.0, 209.5)),
    ("RTX 4090", (1008.0, 165.0)),
)

# Backwards-compatible mapping view
_GPU_PEAK_SPECS: dict[str, tuple[float, float]] = dict(_GPU_PEAK_SPECS_ORDERED)


def device_peak_specs(device_name: str) -> tuple[float, float]:
    """Return (peak_hbm_gbps, peak_fp16_tflops) for a CUDA device name."""
    normalized = re.sub(r"[-_]+", " ", (device_name or "").upper())
    normalized = re.sub(r"\s+", " ", normalized).strip()
    for key, specs in _GPU_PEAK_SPECS_ORDERED:
        if key in normalized:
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
    roofline_mode: Literal["memory", "compute"] = "memory",
    device_name: str = "",
    peak_gbps: float | None = None,
    peak_tflops: float | None = None,
) -> float:
    """Compute true ridge-point roofline utilization in [0, 1].

    Uses t_roof = max(bytes / peak_bw, flops / peak_flops) so mixed shapes
    (e.g., compute-bound prefill vs memory-bound decode) are evaluated against
    their true physical bottleneck rather than a single static label.
    """
    _ = roofline_mode  # Retained for API compatibility; ridge-point roofline handles both regimes.
    if latency_ms <= 0.0 or not math.isfinite(latency_ms):
        return 0.0
    sec = latency_ms * 1e-3
    spec_gbps, spec_tflops = device_peak_specs(device_name)
    eff_gbps = float(peak_gbps) if (peak_gbps is not None and peak_gbps > 0.0) else spec_gbps
    eff_tflops = (
        float(peak_tflops) if (peak_tflops is not None and peak_tflops > 0.0) else spec_tflops
    )

    t_mem = (float(bytes_transferred) / (eff_gbps * 1e9)) if (bytes_transferred > 0 and eff_gbps > 0) else 0.0
    t_comp = (float(flops) / (eff_tflops * 1e12)) if (flops > 0 and eff_tflops > 0) else 0.0
    t_roof = max(t_mem, t_comp)
    if t_roof <= 0.0 or not math.isfinite(t_roof):
        return 0.0
    util = t_roof / sec
    return max(0.0, min(1.0, util))


def _sanitize_positive(val: float) -> float:
    if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(val) or val <= 0.0:
        return 0.0
    return float(val)


def _sanitize_nonneg(val: float) -> float:
    if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(val) or val < 0.0:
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
    compile_elapsed_sec: float = 0.0,
    timing_cv: float = 0.0,
    custom_kernel_ratio: float = 0.0,
) -> dict[str, int | float]:
    """Compute Harbor-compatible reward dictionary with strict multi-gate enforcement.

    All returned values are strictly finite ints or floats so Harbor's
    `Verifier._parse_reward_json()` accepts them cleanly.
    """
    compile_sec = round(_sanitize_nonneg(compile_elapsed_sec), 3)
    custom_ratio = round(max(0.0, min(1.0, _sanitize_nonneg(custom_kernel_ratio))), 4)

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
            "compile_elapsed_sec": compile_sec,
            "timing_cv": 0.0,
            "custom_kernel_ratio": custom_ratio,
            "fast_1": 0,
            "fast_1_5": 0,
            "fast_2": 0,
            "beats_strong": 0,
            "fast_strong_1_25": 0,
            "fast_strong_1_5": 0,
            "fast_strong_2": 0,
            "target_hit": 0,
            "tier": int(config.tier),
        }

    s_eager = _sanitize_positive(speedup_vs_eager)
    s_strong = _sanitize_positive(speedup_vs_strong)
    util = max(0.0, min(1.0, _sanitize_positive(roofline_util)))
    cv = round(_sanitize_nonneg(timing_cv), 4)

    floor = float(config.eager_floor)
    mid = float(config.mid_ratio)
    target = float(config.strong_target)

    if s_strong <= floor:
        reward = 0.10
    elif s_strong <= mid:
        progress = math.log(s_strong / floor) / math.log(mid / floor)
        reward = 0.10 + 0.40 * progress
    else:
        progress = min(1.0, math.log(s_strong / mid) / math.log(target / mid))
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
        "compile_elapsed_sec": compile_sec,
        "timing_cv": cv,
        "custom_kernel_ratio": custom_ratio,
        "fast_1": int(s_eager >= 1.0),
        "fast_1_5": int(s_eager >= 1.5),
        "fast_2": int(s_eager >= 2.0),
        "beats_strong": int(s_strong >= 1.0),
        "fast_strong_1_25": int(s_strong >= 1.25),
        "fast_strong_1_5": int(s_strong >= 1.5),
        "fast_strong_2": int(s_strong >= 2.0),
        "target_hit": int(reward >= 1.0),
        "tier": int(config.tier),
    }
