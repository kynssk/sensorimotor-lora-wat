#!/bin/bash
# Short pipeline check. Adapters written here are not the Phase 2B experiment.
set -euo pipefail
cd "$(dirname "$0")/../.."
source .venv/bin/activate
export MPLCONFIGDIR=/tmp/mpl
unset P2A_DATA P2A_CONFIG
echo "=== resume ==="
python phase2b/scripts/smoke_resume.py
echo "=== smoke pipeline ==="
python phase2b/scripts/run_seed.py --seed-id s2 --smoke --role work
echo "=== smoke pipeline second pass (must skip) ==="
python phase2b/scripts/run_seed.py --seed-id s2 --smoke --role work
skip_n=$(grep -c "SKIP " phase2b/smoke/pipeline/logs/pipeline_s2.log || true)
echo "skip_lines=${skip_n}"
if [ "${skip_n}" -lt 20 ]; then
  echo "expected at least 20 SKIP lines from the second pass" >&2
  exit 1
fi
echo "=== postcheck ==="
python phase2b/scripts/smoke_postcheck.py
python phase2b/scripts/check_machine.py --role home || true
python phase2b/scripts/check_machine.py --role work
echo "SMOKE ALL PASSED"
