# Retest or explore: scaling RL, plate by plate

The question: at the same well budget, does a policy trained by RL at increasing training budgets beat fixed
sampling and the strongest scripted rule at predicting how unseen cell lines respond to drugs, and where does
extra RL training stop helping?

Each campaign gives a planner 384 wells (4 plates of 96) to learn one cell line's response to 384 drugs. For
each well it chooses between a first test of a new drug and an independent repeat of a drug already read.
Every reading is replayed from the PRISM Repurposing 19Q4 primary screen, where each (cell line, drug) pair
was read on 3 replicate plates: plate A is the first test, plate B the repeat, plate C is held out and used
only for scoring. So a repeat is offered only because a real second measurement exists, it costs a well like
any other reading, and a third measurement stays hidden. No experiment runs.

## Frozen before any training (commit 3ad44ed)

- `frozen/split.json`: 80 test lines and 275 training lines (the rest of the population, minus v0's 20 evaluation
  lines). The test lines are a fresh seeded draw from the pilot's training lines that v0 never inspected and that
  were never test lines before; no policy scored here was trained on them. `freeze.py` and `split.json` call them
  never evaluated, meaning never a test line: as training lines they had been used in earlier training and
  development.
- `frozen/plan.json`: the planners, RL seeds (0 to 3) and budgets (0, 64, 256, 1,024, 4,096 and 16,384
  episodes), the metrics, the bootstrap, the 2 decision rules, the hashes of every file that defines the
  campaigns, the planners and the training, and the prespecified error level: E = 0.7306, the pooled error that
  fixed sampling reaches with all 384 wells on the training lines (an error cut of 26.9%).

The 3 commits that add `scaling/` were made on 5 Dec, at their author dates (PST, UTC-8: this one at 16:07:16;
training started at 16:07:53, `out/train_wall.txt`), and copied into this repository on 6 Dec, their commit dates.

## Frozen before test play

`out/frozen_policies.json` records the hash of the code that plays the test lines (`common.py`, `evaluate.py`,
`freeze_policies.py`), taken before any test line was played, and of every trained checkpoint, each taken before it
played a test line. It went in 2 stages: the checkpoints up to 4,096 episodes were scored while the 16,384-episode
training, whose settings the plan fixed and which never sees a test line, was still running. `report.py`, which
pools the saved plates and applies the 2 decision rules, is not hashed; it was committed with the evaluation code,
before any test play, and has not changed since.

## Planners

- Fixed sampling ("never retest" in the main README): test each drug once, in library order, never repeat.
- Standard repeat rule ("the fixed baseline" in the main README, `agent_work/rule_baseline.py`): repeat any first
  reading more than 2 plate-noise SDs from its prior.
- Rule v2's planner (value of information): the strongest scripted planner so far.
- RL: the replay pilot's policy (14 features, 16 hidden units, REINFORCE with a Plackett-Luce well sampler),
  trained on the training lines only, played deterministically (each plate's top-scoring wells).

All planners share one estimator (rule v2's predict, unchanged) and one reference pool (library, plate noise
and priors from the training lines only). Only the wells differ.

## Metrics

- Error by plate: pooled over campaigns, E(w) = sum of MSE / sum of prior MSE after 96, 192, 288 and 384 wells.
  Error cut = 1 - E.
- Wells to reach the error level, linear between plate ends; share of campaigns at or below it after each plate.
- 95% intervals from resampling test lines (4,000 draws); RL means over seeds also resample the seeds.

## Run it

    bash scaling/run_all.sh /tmp/scaling-rerun          # everything, about 3 hours on a 10-core laptop
    .venv/bin/python -m scaling.evaluate --smoke        # code check on 2 training lines; never touches a test line
    .venv/bin/python -m scaling.report --smoke

## Checks

- `scaling/train.py` reproduces the replay pilot's seed-0 checkpoint at 256 episodes bit for bit on the
  pilot's split (same arrays, same training log for 8 updates).
- The smoke evaluation asserts that every planner's plate-4 score equals `pilot/env.py`'s own `play()`
  exactly, so scoring after each plate does not change any planner's choices.
- `python -m scaling.freeze --check` redraws the split and recomputes the error level from scratch.
- Every evaluation checks the hashes of the frozen files and of every checkpoint first.

## Results

By the decision rules frozen in the plan, on the 240 test campaigns:

- Winner at 384 wells: the rule v2 planner, error cut 31.3% (95% interval 27.8 to 34.7), ahead of every other
  planner.
- RL: 64 and 256 episodes scored below the untrained policy (within the noise); from 256 episodes on, each
  larger budget scored higher, by smaller steps (+1.91, +0.83 and +0.60 points; 16,384 minus 4,096: +0.60, +0.05
  to +1.34). At 16,384 episodes: 30.5% (27.0 to 33.9), 2.25 points above fixed sampling (1.56 to 2.90) and 0.78
  below rule v2 (0.44 to 1.15). By the frozen rule no plateau is reached within the budgets.
- Wells to reach the prespecified error level (linear between plate ends): rule v2 212 (95% interval 125 to
  336), RL at 16,384 episodes 253 (167 to 379), fixed sampling 336 (228 to more than 384).

Details: `out/results/RESULTS.md` and `out/results/summary.json`; one row per planner x campaign x plate in
`out/results/plates_stage*.csv`.
