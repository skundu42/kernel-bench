#!/usr/bin/env bash
set -euo pipefail

# Smoke-test all 12 tasks on Modal L4 GPUs:
#   1) Oracle run (--agent oracle) -> expects pass_rate = 1.0 and anticheat_pass_rate = 1.0
#   2) No-op run (--agent nop)     -> expects pass_rate = 0.0 and mean_reward = 0.0

echo "==> Running Harbor lint across all tasks..."
harbor lint tasks/*

echo "==> Running Oracle sanity evaluation on Modal (L4)..."
rm -rf jobs/oracle-sanity jobs/nop-sanity
harbor run --config configs/job_modal_l4.yaml --agent oracle --job-name oracle-sanity

echo "==> Running No-Op baseline on Modal (L4)..."
harbor run --config configs/job_modal_l4.yaml --agent nop --job-name nop-sanity

echo "==> Summary:"
python3 - <<'PY'
import json
from pathlib import Path

for name in ("oracle-sanity", "nop-sanity"):
    p = Path("jobs") / name / "result.json"
    if p.is_file():
        print(f"--- {name} ---")
        print(p.read_text())
PY
