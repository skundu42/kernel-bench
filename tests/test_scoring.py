"""Unit tests for roofline-grounded scoring, GPU SKU specs, and Harbor UvScript metric.py."""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from harness.scoring import (
    TaskScoringConfig,
    compute_reward,
    compute_roofline_utilization,
    device_peak_specs,
    geometric_mean,
)
from metric import compute_metrics

ROOT = Path(__file__).resolve().parent.parent


def _resolve_harbor_python() -> Path | None:
    env_py = os.environ.get("HARBOR_PYTHON")
    if env_py and Path(env_py).is_file():
        return Path(env_py)
    harbor_bin = shutil.which("harbor")
    if harbor_bin:
        cand = Path(harbor_bin).resolve().parent / "python"
        if cand.is_file():
            return cand
    return None


HARBOR_PY = _resolve_harbor_python()


def test_strict_gates_force_zero_reward():
    cfg = TaskScoringConfig(tier=2, strong_target=1.5, roofline_mode="memory")
    base = dict(
        compiled_ok=True,
        anticheat_ok=True,
        sanitizer_ok=True,
        compile_budget_ok=True,
        correct=True,
        memory_ok=True,
        speedup_vs_eager=2.5,
        speedup_vs_strong=1.4,
        roofline_util=0.8,
        config=cfg,
        compile_elapsed_sec=4.25,
        timing_cv=0.012,
        custom_kernel_ratio=0.98,
    )
    ok_res = compute_reward(**base)
    assert ok_res["reward"] > 0.8
    assert ok_res["fast_2"] == 1
    assert ok_res["fast_strong_1_25"] == 1
    assert ok_res["fast_strong_1_5"] == 0
    assert ok_res["fast_strong_2"] == 0
    assert ok_res["target_hit"] == 0
    assert ok_res["compile_elapsed_sec"] == 4.25
    assert ok_res["timing_cv"] == 0.012
    assert ok_res["custom_kernel_ratio"] == 0.98

    for gate in (
        "compiled_ok",
        "anticheat_ok",
        "sanitizer_ok",
        "compile_budget_ok",
        "correct",
        "memory_ok",
    ):
        bad = dict(base)
        bad[gate] = False
        res = compute_reward(**bad)
        assert res["reward"] == 0.0, f"Gate {gate} failure did not force 0 reward"
        assert res["fast_1"] == 0
        assert res["fast_1_5"] == 0
        assert res["fast_2"] == 0
        assert res["beats_strong"] == 0
        assert res["fast_strong_1_25"] == 0
        assert res["fast_strong_1_5"] == 0
        assert res["fast_strong_2"] == 0
        assert res["target_hit"] == 0


def test_piecewise_monotonic_scoring_default_and_custom_mid_ratio():
    cfg = TaskScoringConfig(tier=3, strong_target=1.5, roofline_mode="compute")

    def score_at(s_strong: float, c: TaskScoringConfig = cfg) -> float:
        return float(
            compute_reward(
                compiled_ok=True,
                anticheat_ok=True,
                sanitizer_ok=True,
                compile_budget_ok=True,
                correct=True,
                memory_ok=True,
                speedup_vs_eager=s_strong * 1.2,
                speedup_vs_strong=s_strong,
                roofline_util=0.5,
                config=c,
            )["reward"]
        )

    assert score_at(0.2) == 0.10
    assert score_at(0.5) == 0.10
    assert 0.10 < score_at(0.75) < 0.50
    assert math.isclose(score_at(1.0), 0.50, rel_tol=1e-5)
    assert 0.50 < score_at(1.25) < 1.00
    assert math.isclose(score_at(1.5), 1.00, rel_tol=1e-5)
    assert score_at(10.0) == 1.00

    # Custom sub-1.0 calibration for cuBLAS-backed tasks (e.g. t3_tiled_gemm_fp16)
    cublas_cfg = TaskScoringConfig(
        tier=3, eager_floor=0.25, mid_ratio=0.60, strong_target=0.90, roofline_mode="compute"
    )
    assert score_at(0.20, cublas_cfg) == 0.10
    assert score_at(0.25, cublas_cfg) == 0.10
    assert 0.25 < score_at(0.40, cublas_cfg) < 0.40
    assert math.isclose(score_at(0.60, cublas_cfg), 0.50, rel_tol=1e-5)
    assert 0.50 < score_at(0.75, cublas_cfg) < 1.00
    assert math.isclose(score_at(0.90, cublas_cfg), 1.00, rel_tol=1e-5)

    # Invalid anchor order raises ValueError
    with pytest.raises(ValueError):
        TaskScoringConfig(tier=3, eager_floor=0.6, mid_ratio=0.5, strong_target=1.0)


def test_geomean_ridge_point_roofline_and_gpu_sku_specs():
    assert math.isclose(geometric_mean([1.0, 4.0]), 2.0, rel_tol=1e-6)
    assert geometric_mean([]) == 0.0

    # Memory-bound shape on H100 SXM (3350 GB/s)
    util_mem = compute_roofline_utilization(
        latency_ms=1.0,
        bytes_transferred=3_350_000_000,
        flops=100,
        roofline_mode="memory",
        device_name="NVIDIA H100 80GB HBM3",
    )
    assert math.isclose(util_mem, 1.0, rel_tol=1e-4)

    # True ridge-point roofline: compute-bound shape even when roofline_mode="memory"
    # On L4 (300 GB/s, 121 TFLOP/s), ridge AI = 403 FLOP/B.
    # 256x4096x11008 GEMM: ~23.1 GFLOPs, ~30 MB -> t_comp = 0.191ms > t_mem = 0.100ms
    util_mixed_comp = compute_roofline_utilization(
        latency_ms=0.191,
        bytes_transferred=30_000_000,
        flops=2 * 256 * 4096 * 11008,
        roofline_mode="memory",
        device_name="NVIDIA L4",
    )
    assert 0.95 <= util_mixed_comp <= 1.0

    # Memory-bound MoE shape even when roofline_mode="compute"
    # On H100 (3350 GB/s, 989 TFLOP/s), AI = 100 FLOP/B < ridge 295 -> memory bound
    util_mixed_mem = compute_roofline_utilization(
        latency_ms=1.0,
        bytes_transferred=1_675_000_000,
        flops=167_500_000_000,
        roofline_mode="compute",
        device_name="NVIDIA H100 SXM5",
    )
    assert math.isclose(util_mixed_mem, 0.5, rel_tol=1e-3)

    # SKU ordering & disambiguation
    assert device_peak_specs("NVIDIA H100 NVL") == (3900.0, 835.0)
    assert device_peak_specs("NVIDIA H100 PCIe") == (2000.0, 756.0)
    assert device_peak_specs("NVIDIA H100 80GB HBM3") == (3350.0, 989.0)
    assert device_peak_specs("NVIDIA A100-SXM4-80GB") == (2039.0, 312.0)
    assert device_peak_specs("NVIDIA A100-PCIE-40GB") == (1555.0, 312.0)
    assert device_peak_specs("NVIDIA A10G") == (600.0, 125.0)
    assert device_peak_specs("NVIDIA L40S") == (864.0, 362.0)
    assert device_peak_specs("NVIDIA L4") == (300.0, 121.0)
    assert device_peak_specs("NVIDIA RTX 6000 Ada Generation") == (960.0, 364.0)
    assert device_peak_specs("NVIDIA GeForce RTX 5090") == (1792.0, 209.5)


def test_metric_py_aggregation_and_edge_cases():
    # Empty list
    empty = compute_metrics([])
    assert empty["num_trials"] == 0
    assert empty["crashed_trial_count"] == 0
    assert empty["correct_rate"] == 0.0
    assert empty["compile_budget_pass_rate"] == 0.0
    assert empty["fast_strong_1_25_rate"] == 0.0
    assert empty["target_hit_rate"] == 0.0

    # All None
    all_none = compute_metrics([None, None])
    assert all_none["num_trials"] == 2
    assert all_none["crashed_trial_count"] == 2
    assert all_none["mean_reward"] == 0.0
    assert all_none["tier_1_reward"] == 0.0

    # Bare crash fallback dict {"reward": 0.0} must NOT pollute tier_1_reward or compile_budget_ok
    bare = compute_metrics([{"reward": 0.0}])
    assert bare["compile_budget_pass_rate"] == 0.0
    assert bare["pass_rate"] == 0.0
    assert bare["tier_1_reward"] == 0.0

    # Full mixed sample
    sample = [
        {
            "reward": 1.0,
            "compiled_ok": 1,
            "anticheat_ok": 1,
            "sanitizer_ok": 1,
            "compile_budget_ok": 1,
            "correct": 1,
            "memory_ok": 1,
            "speedup_vs_eager": 2.4,
            "speedup_vs_strong": 1.6,
            "roofline_util": 0.7,
            "compile_elapsed_sec": 3.0,
            "timing_cv": 0.01,
            "fast_1": 1,
            "fast_1_5": 1,
            "fast_2": 1,
            "beats_strong": 1,
            "fast_strong_1_25": 1,
            "fast_strong_1_5": 1,
            "fast_strong_2": 0,
            "target_hit": 1,
            "tier": 1,
        },
        {
            "reward": 0.4,
            "compiled_ok": 1,
            "anticheat_ok": 1,
            "sanitizer_ok": 1,
            "compile_budget_ok": 1,
            "correct": 1,
            "memory_ok": 1,
            "speedup_vs_eager": 1.25,
            "speedup_vs_strong": 0.8,
            "roofline_util": 0.4,
            "compile_elapsed_sec": 9.0,
            "timing_cv": 0.03,
            "fast_1": 1,
            "fast_1_5": 0,
            "fast_2": 0,
            "beats_strong": 0,
            "fast_strong_1_25": 0,
            "fast_strong_1_5": 0,
            "fast_strong_2": 0,
            "target_hit": 0,
            "tier": 4,
        },
        None,  # Crashed trial
    ]
    m = compute_metrics(sample)
    assert math.isclose(m["mean_reward"], 1.4 / 3, rel_tol=1e-5)
    # Weighted: (1.0*1 + 0.4*4 + 0.0*1) / (1 + 4 + 1) = 2.6 / 6
    assert math.isclose(m["difficulty_weighted_reward"], 2.6 / 6, rel_tol=1e-5)
    assert math.isclose(m["pass_rate"], 2 / 3, rel_tol=1e-5)
    assert math.isclose(m["correct_rate"], 2 / 3, rel_tol=1e-5)
    assert math.isclose(m["compile_budget_pass_rate"], 2 / 3, rel_tol=1e-5)
    assert math.isclose(m["fast_strong_1_25_rate"], 1 / 3, rel_tol=1e-5)
    assert math.isclose(m["fast_strong_1_5_rate"], 1 / 3, rel_tol=1e-5)
    assert math.isclose(m["fast_strong_2_rate"], 0.0, rel_tol=1e-5)
    assert math.isclose(m["target_hit_rate"], 1 / 3, rel_tol=1e-5)
    assert m["crashed_trial_count"] == 1
    assert math.isclose(m["mean_compile_sec"], 6.0, rel_tol=1e-5)
    assert math.isclose(m["max_compile_sec"], 9.0, rel_tol=1e-5)
    assert math.isclose(m["mean_timing_cv"], 0.02, rel_tol=1e-5)
    assert m["tier_1_reward"] == 1.0
    assert m["tier_4_reward"] == 0.4
    assert m["num_trials"] == 3


@pytest.mark.skipif(HARBOR_PY is None, reason="Harbor python runtime not found")
def test_metric_py_via_harbor_uv_script():
    """Verify metric.py works end-to-end when invoked by Harbor's UvScript class."""
    script = (
        "import json\n"
        "from pathlib import Path\n"
        "from harbor.metrics.uv_script import UvScript\n"
        f"m = UvScript(Path({str(ROOT / 'metric.py')!r}))\n"
        "res = m.compute([\n"
        "  {'reward': 0.9, 'compiled_ok': 1, 'anticheat_ok': 1, 'sanitizer_ok': 1, "
        "'compile_budget_ok': 1, 'correct': 1, 'memory_ok': 1, 'speedup_vs_eager': 2.0, "
        "'speedup_vs_strong': 1.3, 'roofline_util': 0.8, 'compile_elapsed_sec': 2.5, "
        "'timing_cv': 0.015, 'fast_1': 1, 'fast_1_5': 1, 'fast_2': 1, 'beats_strong': 1, "
        "'fast_strong_1_25': 1, 'fast_strong_1_5': 0, 'fast_strong_2': 0, 'target_hit': 0, 'tier': 2},\n"
        "  None,\n"
        "])\n"
        "print(json.dumps(res))\n"
    )
    proc = subprocess.run(
        [str(HARBOR_PY), "-c", script],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    parsed = json.loads(proc.stdout.strip().splitlines()[-1])
    assert parsed["num_trials"] == 2
    assert parsed["crashed_trial_count"] == 1
    assert parsed["mean_reward"] == 0.45
    assert parsed["tier_2_reward"] == 0.9
    assert parsed["fast_strong_1_25_rate"] == 0.5
