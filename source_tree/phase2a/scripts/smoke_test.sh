#!/bin/bash
# Pre-run smoke test: every condition trains 4 iterations (fresh LoRA, separate output root) and every task type
# is run on 3 items for the baseline and for each condition's it4 checkpoint. Outputs: phase2a/smoke/ (never used
# by the main experiment).
set -euo pipefail
cd "$(dirname "$0")"
PY=../../.venv/bin/python
SA=../smoke/adapters
SR=../smoke/results
TASKS="rating__sm11__valid rating__sm4__test rating__ctrl_a__recall rating__ctrl_b__valid wat if"
for c in sm_full shuffled_full sm_reduced shuffled_reduced control_a control_b; do
  $PY train.py --condition $c --iters 4 --checkpoints 2 4 --val-at 0 4 --valid-limit 8 --out-root $SA 2>&1 | grep -E "START|DONE|val_loss|train_loss"
done
$PY evaluate.py --model baseline --results-root $SR --limit 3 2>&1 | grep -v Warning
for c in sm_full shuffled_full sm_reduced shuffled_reduced control_a control_b; do
  $PY evaluate.py --model $c --iteration 4 --adapters-root $SA --results-root $SR --limit 3 --extra-tasks $TASKS 2>&1 | grep -v Warning
done
