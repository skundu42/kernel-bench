#!/bin/bash
set -u

mkdir -p /logs/verifier
python3 /tests/verify_task.py
VERIFY_RC=$?

pytest --ctrf /logs/verifier/ctrf.json /tests/test_outputs.py -rA
PYTEST_RC=$?

if [ ! -f /logs/verifier/reward.json ]; then
  echo '{"reward": 0.0}' > /logs/verifier/reward.json
fi

exit $((VERIFY_RC != 0 ? VERIFY_RC : PYTEST_RC))
