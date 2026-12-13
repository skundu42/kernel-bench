#!/usr/bin/env bash
set -euo pipefail

# Smoke-test all tasks on Modal L4 GPUs:
#   0) Verify harness sync parity, unit tests, and Harbor lint
#   1) Oracle run (--agent oracle) -> asserts pass_rate == 1.0, correct_rate == 1.0, anticheat_pass_rate == 1.0
#   2) No-op run (--agent nop)     -> asserts pass_rate == 0.0, mean_reward == 0.0

echo "==> Checking harness sync & dataset.toml parity..."
python3 harness/sync_tasks.py --check

echo "==> Running unit test suite..."
python3 -m pytest tests/ -q

echo "==> Running Harbor lint across all tasks..."
harbor lint tasks/*

echo "==> Running Oracle sanity evaluation on Modal (L4)..."
rm -rf jobs/oracle-sanity jobs/nop-sanity
harbor run --config configs/job_modal_l4.yaml --agent oracle --job-name oracle-sanity

echo "==> Running No-Op baseline on Modal (L4)..."
harbor run --config configs/job_modal_l4.yaml --agent nop --job-name nop-sanity

echo "==> Validating Oracle and No-Op results..."
python3 - <<'PY'
import json
import sys
from pathlib import Path


def _extract_metrics(result_data: dict) -> dict:
    # Harbor result.json stores custom uv-script metrics under stats.evals[*].metrics
    stats = result_data.get("stats", {})
    evals = stats.get("evals", {})
    if isinstance(evals, dict):
        for ev in evals.values():
            metrics = ev.get("metrics")
            if isinstance(metrics, list):
                for m in metrics:
                    if isinstance(m, dict) and "pass_rate" in m:
                        return m
            elif isinstance(metrics, dict) and "pass_rate" in metrics:
                return metrics
    if "pass_rate" in result_data:
        return result_data
    return {}


for name in ("oracle-sanity", "nop-sanity"):
    p = Path("jobs") / name / "result.json"
    if not p.is_file():
        print(f"ERROR: Missing expected result file {p}", file=sys.stderr)
        sys.exit(1)
    data = json.loads(p.read_text(encoding="utf-8"))
    print(f"--- {name} ---")
    print(json.dumps(data, indent=2))
    metrics = _extract_metrics(data)
    if not metrics:
        print(f"ERROR: Could not locate metric summary in {p}", file=sys.stderr)
        sys.exit(1)

    if name == "oracle-sanity":
        assert metrics.get("pass_rate") == 1.0, f"Oracle pass_rate != 1.0: {metrics}"
        assert metrics.get("anticheat_pass_rate") == 1.0, (
            f"Oracle anticheat_pass_rate != 1.0: {metrics}"
        )
        assert metrics.get("correct_rate", 1.0) == 1.0, f"Oracle correct_rate != 1.0: {metrics}"
        assert float(metrics.get("mean_reward", 0.0)) > 0.0, f"Oracle mean_reward <= 0: {metrics}"
    else:
        assert metrics.get("pass_rate") == 0.0, f"Nop pass_rate != 0.0: {metrics}"
        assert float(metrics.get("mean_reward", 1.0)) == 0.0, f"Nop mean_reward != 0.0: {metrics}"

print("ALL MODAL ORACLE & NOP ASSERTIONS PASSED.")
PY
