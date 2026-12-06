#!/usr/bin/env bash
# Scaling benchmark, end to end, from the frozen split and plan in scaling/frozen/:
# check the freeze reproduces, train 4 seeds to 16,384 episodes, freeze the checkpoints, play the 80 test lines
# plate by plate, report. CPU only: about 2 hours of training on 4 free performance cores, then about an hour
# of evaluation. Historical PRISM plates are replayed; no experiment runs.
# The committed results were frozen and evaluated in 2 stages (budgets up to 4,096, then 16,384); one stage
# gives the same rows, because every play is deterministic and independent of the others.
# Usage: bash scaling/run_all.sh [OUT]   (default scaling/out, where the committed results live; use a new folder to rerun)
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${1:-scaling/out}
PY=.venv/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
$PY -m scaling.freeze --check
mkdir -p "$OUT"
pids=()
for s in 0 1 2 3; do
  $PY -m scaling.train --seed "$s" --out "$OUT" > "$OUT/train_seed$s.txt" 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
$PY -m scaling.freeze_policies --max-budget 16384 --out "$OUT"
$PY -m scaling.evaluate --stage 1 --out "$OUT"
$PY -m scaling.report --out "$OUT"
