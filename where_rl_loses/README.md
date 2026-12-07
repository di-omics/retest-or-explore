# Where RL loses to rule v2

At 384 wells the scaling run's RL policies (4 seeds, 16,384 training episodes) score 0.78 percentage points below
rule v2's planner: 30.49% against 31.27% (the main README writes this gap as 0.0078). This folder finds where in a
campaign that gap comes from. It replays rule v2's planner and the 4 saved policies on the scaling run's 240 test
campaigns with each of the 4 plates planned by one or the other, in all 16 combinations, and splits the gap by plate.
A plate's part is the rise in the final score when rule v2's planner instead of RL plans that plate, averaged over
every order of handing the 4 plates over (a Shapley split).

Nothing is trained and no new data are used: the saved checkpoints (hashes checked against
`scaling/out/frozen_policies.json`), the same campaigns and readings, and rule v2's estimator for every prediction,
as in the scaling run, so only the choice of wells differs. This analysis was not in the scaling run's frozen plan:
it was designed after the scaling results, on the same 80 test lines, and its intervals are not adjusted for its many
comparisons. Below, "rule v2" means rule v2's planner.

**Result: RL loses in the endgame.** Plates 3 and 4 carry 0.67 of the 0.78 points (86% of the gap), plate 1 only
0.02. When rule v2 plans only the last plate of RL's campaigns, the score rises by 0.52 points (95% interval 0.22 to
0.85). Full results, tables and checks: [RESULTS.md](RESULTS.md). Scores here are in percent, as in the scaling run's
[RESULTS.md](../scaling/out/results/RESULTS.md); the main README writes them as fractions (30.49% = 0.305).

## Run it

From the repo root, after the first 4 commands in the main README's [Run](../README.md#run) section:

    bash where_rl_loses/run_all.sh

About 1.5 hours on a 10-core laptop, CPU only, most of it the 2 replays (steps 2 and 9, 6 workers each). Its only
argument is the number of workers for the 2 replays (for example `bash where_rl_loses/run_all.sh 4`); unlike the
scaling run's script it takes no output folder. It rewrites in place the JSON files in `out/`, the 2 replay arrays
(`out/replay.npz`, about 23 MB, and `out/replay_shapley.npz`; neither is committed) and `RESULTS.md`. A rerun should
change only the wall-clock fields (`wall_seconds`) of `out/step2_replay.json` and `out/step9_shapley.json`.

## Steps

Numbered in the order they were written (step 6 became `report.py`); `run_all.sh` runs them in dependency order.

| Script | What it does | Writes |
|---|---|---|
| `step1_plates.py` | The gap by plate, campaign, line and tissue, from the scaling run's per-plate results alone | `out/step1_plates.json` |
| `step2_replay.py` | Replays rule v2, the 4 policies, and planners that switch after 1, 2 or 3 plates (8 of the 16 assignments); checks every pure planner's per-plate error against the scaling run's results | `out/replay.npz`, `out/step2_replay.json` |
| `step3_decompose.py` | The gap by plate and by drug status (0, 1 or 2 readings), and the first-plate picks; its intervals resample lines only, and RESULTS.md uses step 10's, which also resample the policies | `out/step3_decompose.json` |
| `step4_check.py` | 12 campaigns played again through `scaling.common`'s own objects, and bookkeeping checks | `out/step4_check.json` |
| `step5_last_plate.py` | Hand-over plate by plate in both directions, the last plate from the same state, and rule v2's value of each last-plate well; its intervals resample lines only, as in step 3 | `out/step5_last_plate.json` |
| `step7_training_trend.py` | Second readings by plate for every saved checkpoint, from the scaling run's results | `out/step7_training_trend.json` |
| `step8_last_plate_drugs.py` | What the drugs each planner reads on the last plate look like | `out/step8_last_plate_drugs.json` |
| `step9_shapley_replay.py` | The other 8 plate assignments | `out/replay_shapley.npz`, `out/step9_shapley.json` |
| `step4b_check_all_swaps.py` | All 14 mixed assignments for all 4 policies on 6 campaigns, played again through `scaling.common` with a fresh campaign per run | `out/step4b_check.json` |
| `step10_intervals.py` | 95% intervals by the scaling run's own rule, and each plate's Shapley share of the gap | `out/step10_intervals.json` |
| `report.py` | `RESULTS.md` from the JSON files; stops if the data no longer support its main claims | `RESULTS.md` |

## Limits

Those of the scaling run (1 public screen, replayed; 1 budget of 384 wells in 4 plates; 1 small network), with the 4
saved policies at 16,384 episodes only. As noted above, the analysis was designed after the scaling results, and its
intervals are not adjusted for its many comparisons. The estimator was built together with rule v2, so it may favour
rule v2. The swap runs are diagnostics, not a new planner, and the split by drug is an attribution, not a causal
split.
