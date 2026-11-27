"""Unit tests for roofline-grounded scoring and Harbor UvScript metric aggregation."""

from __future__ import annotations

import json
import math
import subprocess
import tempfile
from pathlib import Path

import pytest

from harness.scoring import (
    TaskScoringConfig,
    compute_reward,
    compute_roofline_utilization,
    geometric_mean,
)
from metric import compute_metrics

ROOT = Path(__file__).resolve().parent.parent
HARBOR_PY = Path("/Users/sk/.local/share/uv/tools/harbor/bin/python")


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
    )
    ok_res = compute_reward(**base)
    assert ok_res["reward"] > 0.8
    assert ok_res["fast_2"] == 1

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


def test_piecewise_monotonic_scoring():
    cfg = TaskScoringConfig(tier=3, strong_target=1.5, roofline_mode="compute")

    def score_at(s_strong: float) -> float:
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
                config=cfg,
            )["reward"]
        )

    assert score_at(0.2) == 0.10
    assert score_at(0.5) == 0.10
    assert 0.10 < score_at(0.75) < 0.50
    assert math.isclose(score_at(1.0), 0.50, rel_tol=1e-5)
    assert 0.50 < score_at(1.25) < 1.00
    assert math.isclose(score_at(1.5), 1.00, rel_tol=1e-5)
    assert score_at(10.0) == 1.00


def test_geomean_and_roofline():
    assert math.isclose(geometric_mean([1.0, 4.0]), 2.0, rel_tol=1e-6)
    assert geometric_mean([]) == 0.0
    # 3.35 TB/s transferred in 1 ms -> 3350 GB/s = 100% H100 HBM util
    util = compute_roofline_utilization(
        latency_ms=1.0,
        bytes_transferred=3_350_000_000,
        flops=100,
        roofline_mode="memory",
        device_name="NVIDIA H100 80GB HBM3",
    )
    assert math.isclose(util, 1.0, rel_tol=1e-4)


def test_metric_py_aggregation():
    sample = [
        {
            "reward": 0.8,
            "compiled_ok": 1,
            "anticheat_ok": 1,
            "sanitizer_ok": 1,
            "compile_budget_ok": 1,
            "correct": 1,
            "memory_ok": 1,
            "speedup_vs_eager": 2.0,
            "speedup_vs_strong": 1.2,
            "roofline_util": 0.7,
            "fast_1": 1,
            "fast_1_5": 1,
            "fast_2": 1,
            "beats_strong": 1,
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
            "fast_1": 1,
            "fast_1_5": 0,
            "fast_2": 0,
            "beats_strong": 0,
            "tier": 4,
        },
        None,  # Crashed trial
    ]
    m = compute_metrics(sample)
    assert math.isclose(m["mean_reward"], 0.4, rel_tol=1e-5)
    # Weighted: (0.8*1 + 0.4*4 + 0.0*1) / (1 + 4 + 1) = 2.4 / 6 = 0.4
    assert math.isclose(m["difficulty_weighted_reward"], 0.4, rel_tol=1e-5)
    assert math.isclose(m["pass_rate"], 2 / 3, rel_tol=1e-5)
    assert m["tier_1_reward"] == 0.8
    assert m["tier_4_reward"] == 0.4
    assert m["num_trials"] == 3


@pytest.mark.skipif(not HARBOR_PY.exists(), reason="Harbor python runtime not found")
def test_metric_py_via_harbor_uv_script():
    """Verify metric.py works end-to-end when invoked by Harbor's UvScript class."""
    with tempfile.TemporaryDirectory() as tmp:
        script = (
            "import json\n"
            "from pathlib import Path\n"
            "from harbor.metrics.uv_script import UvScript\n"
            f"m = UvScript(Path({str(ROOT / 'metric.py')!r}))\n"
            "res = m.compute([\n"
            "  {'reward': 0.9, 'compiled_ok': 1, 'anticheat_ok': 1, 'sanitizer_ok': 1, "
            "'compile_budget_ok': 1, 'correct': 1, 'memory_ok': 1, 'speedup_vs_eager': 2.0, "
            "'speedup_vs_strong': 1.2, 'roofline_util': 0.8, 'fast_1': 1, 'fast_1_5': 1, "
            "'fast_2': 1, 'beats_strong': 1, 'tier': 2},\n"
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
        assert parsed["mean_reward"] == 0.45
        assert parsed["tier_2_reward"] == 0.9
