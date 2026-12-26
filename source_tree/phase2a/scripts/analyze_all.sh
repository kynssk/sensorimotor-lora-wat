#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
SEED=${1:-s1}
PY=../../.venv/bin/python
export MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp/mpl}
$PY analyze_training.py --seed-id "$SEED"
$PY analyze_rating.py --seed-id "$SEED"
$PY wat_analysis.py --seed-id "$SEED"
$PY analyze_if.py --seed-id "$SEED"
$PY make_figures.py --seed-id "$SEED"
echo "analysis + figures done for $SEED"
