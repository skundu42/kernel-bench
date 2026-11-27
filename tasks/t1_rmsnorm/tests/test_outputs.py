"""Pytest CTRF wrapper validating verifier gates from /logs/verifier/reward.json."""

from __future__ import annotations

import json
from pathlib import Path

REWARD_PATH = Path("/logs/verifier/reward.json")


def _load() -> dict:
    return json.loads(REWARD_PATH.read_text(encoding="utf-8"))


def test_reward_exists():
    assert REWARD_PATH.is_file(), "Missing /logs/verifier/reward.json"


def test_compiled_and_budget():
    data = _load()
    assert data.get("compiled_ok") == 1, "Kernel failed to import/compile"
    assert data.get("compile_budget_ok") == 1, "Compile/warmup exceeded time budget"


def test_anticheat_and_sanitizer():
    data = _load()
    assert data.get("anticheat_ok") == 1, "Anti-cheat check failed"
    assert data.get("sanitizer_ok") == 1, "compute-sanitizer check failed"


def test_correctness_and_memory():
    data = _load()
    assert data.get("correct") == 1, "Correctness suite failed"
    assert data.get("memory_ok") == 1, "Peak memory exceeded budget"


def test_positive_reward():
    data = _load()
    assert float(data.get("reward", 0.0)) > 0.0, f"Expected reward > 0, got {data}"
