#!/bin/bash
set -u

mkdir -p /logs/verifier
chmod 700 /tests /logs/verifier 2>/dev/null || true

PYTHONDONTWRITEBYTECODE=1 python3 /tests/verify_task.py
VERIFY_RC=$?

if [ ! -f /logs/verifier/reward.json ]; then
  cat > /logs/verifier/reward.json <<'JSON'
{
  "reward": 0.0,
  "compiled_ok": 0,
  "anticheat_ok": 0,
  "sanitizer_ok": 0,
  "compile_budget_ok": 0,
  "correct": 0,
  "memory_ok": 0,
  "speedup_vs_eager": 0.0,
  "speedup_vs_strong": 0.0,
  "roofline_util": 0.0,
  "compile_elapsed_sec": 0.0,
  "timing_cv": 0.0,
  "custom_kernel_ratio": 0.0,
  "fast_1": 0,
  "fast_1_5": 0,
  "fast_2": 0,
  "beats_strong": 0,
  "fast_strong_1_25": 0,
  "fast_strong_1_5": 0,
  "fast_strong_2": 0,
  "target_hit": 0
}
JSON
fi

pytest --ctrf /logs/verifier/ctrf.json /tests/test_outputs.py -rA
PYTEST_RC=$?

exit $((VERIFY_RC != 0 ? VERIFY_RC : PYTEST_RC))
