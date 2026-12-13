"""Pytest CTRF wrapper validating verifier gates from /logs/verifier/reward.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

REWARD_PATH = Path("/logs/verifier/reward.json")
REPORT_PATH = Path("/logs/verifier/benchmark_report.json")


def _load_reward() -> dict[str, Any]:
    return json.loads(REWARD_PATH.read_text(encoding="utf-8"))


def _load_report() -> dict[str, Any]:
    if not REPORT_PATH.is_file():
        return {}
    try:
        return json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _diag_summary() -> str:
    rep = _load_report()
    if not rep:
        return "(no benchmark_report.json available)"
    parts: list[str] = []
    viols = rep.get("violations") or []
    if viols:
        parts.append(f"violations={viols[:5]}")
    failures = rep.get("correctness_failures") or []
    if failures:
        parts.append(f"correctness_failures={failures[:5]}")
    if "compile_elapsed_sec" in rep:
        parts.append(f"compile_elapsed_sec={rep['compile_elapsed_sec']}")
    if "peak_memory_delta_bytes" in rep:
        parts.append(
            f"peak_memory_delta_bytes={rep['peak_memory_delta_bytes']} "
            f"(budget={rep.get('memory_budget_bytes')})"
        )
    return "; ".join(parts) if parts else "(no additional diagnostics)"


def test_reward_exists():
    assert REWARD_PATH.is_file(), "Missing /logs/verifier/reward.json"


def test_compiled_and_budget():
    data = _load_reward()
    assert data.get("compiled_ok") == 1, f"Kernel failed to import/compile: {_diag_summary()}"
    assert data.get("compile_budget_ok") == 1, (
        f"Compile/warmup exceeded time budget: {_diag_summary()}"
    )


def test_anticheat_and_sanitizer():
    data = _load_reward()
    assert data.get("anticheat_ok") == 1, f"Anti-cheat check failed: {_diag_summary()}"
    assert data.get("sanitizer_ok") == 1, f"compute-sanitizer check failed: {_diag_summary()}"


def test_correctness_and_memory():
    data = _load_reward()
    assert data.get("correct") == 1, f"Correctness suite failed: {_diag_summary()}"
    assert data.get("memory_ok") == 1, f"Peak memory exceeded budget: {_diag_summary()}"


def test_positive_reward():
    data = _load_reward()
    assert float(data.get("reward", 0.0)) > 0.0, (
        f"Expected reward > 0, got {data}; {_diag_summary()}"
    )
