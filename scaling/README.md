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

## Frozen before any training (commit 8b792df)

- `frozen/split.json`: 80 test lines, a fresh seeded draw from lines that no earlier work inspected or
  evaluated; 275 training lines (the rest of the population, minus v0's 20 evaluation lines).
- `frozen/plan.json`: the planners, RL seeds (0 to 3) and budgets (0, 64, 256, 1,024, 4,096 and 16,384
  episodes), the metrics, the bootstrap, the 2 decision rules, the hashes of every file that defines the
  benchmark, and the prespecified error level: E = 0.7306, the pooled error that fixed sampling reaches with
  all 384 wells on the training lines (an error cut of 26.9%).

## Planners

- Fixed sampling: test each drug once, in library order, never repeat.
- Standard repeat rule: repeat any first reading more than 2 plate-noise SDs from its prior.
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

    bash scaling/run_all.sh /tmp/scaling-rerun          # everything, about 3 hours on this Mac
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
- RL keeps improving through 16,384 training episodes: 30.5% (27.0 to 33.9), 2.25 points above fixed sampling
  (1.56 to 2.90) and 0.78 below rule v2 (0.44 to 1.15), with smaller steps at each budget (16,384 minus 4,096:
  +0.60, +0.05 to +1.34). By the frozen rule no plateau is reached within the budgets.
- Wells to reach the prespecified error level: rule v2 212, RL at 16,384 episodes 253, fixed sampling 336.

Details: `out/results/RESULTS.md` and `out/results/summary.json`; one row per planner x campaign x plate in
`out/results/plates_stage*.csv`.
