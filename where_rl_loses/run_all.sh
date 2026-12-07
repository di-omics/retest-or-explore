#!/usr/bin/env bash
# Where RL loses to rule v2, end to end: replay the scaling run's saved policies and rule v2 on its 240 test
# campaigns with the 4 plates split between them, check the replays, compute the intervals and build RESULTS.md.
# No training and no new data; CPU only, about 1.5 hours on a 10-core laptop. Rewrites the JSON files in
# where_rl_loses/out/, the 2 replay arrays there (not committed) and RESULTS.md.
# Usage: bash where_rl_loses/run_all.sh [WORKERS]   (workers for the 2 replays, steps 2 and 9; default 6)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
W=${1:-6}
[[ "$W" =~ ^[1-9][0-9]*$ ]] || { echo "usage: bash where_rl_loses/run_all.sh [WORKERS]   (a number; writes in place)" >&2; exit 2; }
D=where_rl_loses
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
$PY $D/step1_plates.py > /dev/null
$PY $D/step2_replay.py --workers "$W"
$PY $D/step3_decompose.py > /dev/null
$PY $D/step4_check.py
$PY $D/step5_last_plate.py > /dev/null
$PY $D/step7_training_trend.py > /dev/null
$PY $D/step8_last_plate_drugs.py > /dev/null
$PY $D/step9_shapley_replay.py --workers "$W"
$PY $D/step4b_check_all_swaps.py
$PY $D/step10_intervals.py
$PY $D/report.py
