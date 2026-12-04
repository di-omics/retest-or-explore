#!/usr/bin/env bash
# RL compute pilot, end to end, from the frozen split in rl/frozen/:
# checks, training-only priors, 3 training seeds in parallel, freeze, evaluation, report, decision trace.
# CPU only; about 30 minutes on a 10-core laptop. Simulated campaigns replay historical PRISM plates.
# Usage: bash rl/run_all.sh [OUT]   (default rl/out, where the committed results live; use a new folder to rerun)
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${1:-rl/out}
PY=.venv/bin/python
LOW=256
HIGH=4096
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
$PY -m rl.check_policy
$PY -m rl.prep
pids=()
for s in 0 1 2; do
  $PY -m rl.train --seed "$s" --episodes "$HIGH" --checkpoints "0,$LOW,1024,$HIGH" --out "$OUT" &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
$PY -m rl.freeze --out "$OUT" --low "$LOW" --high "$HIGH"
$PY -m rl.evaluate --out "$OUT" --workers 6
$PY -m rl.report --out "$OUT"
$PY -m rl.trace --out "$OUT"
