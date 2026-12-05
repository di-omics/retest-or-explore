# RL compute pilot

Question: at a fixed measurement budget, does more RL training compute help a policy choose between a new
measurement and an independent repeat?

Everything here is simulation on historical data. Each campaign replays PRISM 19Q4 plate readings on one cell
line with v0's environment and grader, unchanged: 384 drugs, 4 plates of 96 wells; a drug's plate A is shown on
its first test, plate B if it is repeated, and plate C is held out for scoring. No new experiments are run and no
instrument is involved. Nothing in `pilot/` or `agent_work/` was edited; the run checks their hashes.

## Two controls

1. **One frozen prediction function for every planner.** v0 let each rule change both its wells and its
   predictions, so its scores mix planning with estimation. Here the primary comparison sends every planner's
   wells through the same frozen function, rule v2's estimator (`agent_work/rule_v2.py`, unchanged): never
   retest, the fixed baseline, rule v2's planner and the learned policy. Only the wells differ. The old
   end-to-end scores (each rule with its own predictions) are reported separately.
2. **Training-only reference pool.** Drug eligibility (the library of drugs that strongly kill at least 5% of
   reference lines), plate noise, between-line SD and priors come from the 295 training lines only, for
   training and evaluation campaigns alike (`rl.common.PoolData`). No evaluation line enters any campaign's
   library, noise or priors. A separate harness check replays v0's end-to-end rules with v0's full pool on
   v0's lines and should reproduce v0's published scores.

## What is compared

- **Fixed baseline planner** (v0): repeat every reading more than 2 noise SDs from its prior, then add new
  drugs in library order.
- **Rule v2 planner**: v0's strongest rule (0.216 end to end on v0's lines).
- **Never retest**: each drug once, in library order.
- **Learned planner**: a 256-parameter network scores every candidate well (a new measurement or a first
  repeat) from the same campaign state every rule sees, and the plate takes the 96 top scores. It is trained by
  REINFORCE: each plate is sampled without replacement (Plackett-Luce), each training campaign is played 4 times
  and each rollout is compared with the other 3 (leave-one-out baseline), and Adam takes a step every 32
  rollouts. The reward is the campaign's score on a training line, through the shared estimator.
- **Training budgets**: low = 256 episodes, high = 4,096 (16x), as checkpoints of one run for each of 3 policy
  seeds; checkpoints at 0 and 1,024 fill in the curve. One episode = one simulated campaign. Learned
  checkpoints are scored as deterministic top-96 planners, and also sampled the way they were trained.

## Protocol

1. **Split, frozen before any training** (`rl/frozen/split.json`, `python -m rl.splits`). All lines come from the
   375 lines with at least 3,000 complete readings, as in v0. v0 had run rules on, or printed, 71 of them. 60 of
   the remaining 304 were drawn as **fresh evaluation lines**. v0's 20 evaluation lines are reused for
   evaluation only and labelled **previously inspected**. The other 295 lines are for training (they include
   v0's dev line). There were enough unused lines: 244 untouched lines were left over and went to training.
2. **Grader frozen with the split** (`rl/frozen/grader.json`): hashes of `pilot/env.py` (campaigns and score)
   and the fixed rules, including the shared estimator.
3. **Training sees training lines only**, with the training-only pool.
4. **Policies frozen after training, before evaluation** (`rl/out/frozen_policies.json`): hashes of every
   checkpoint and of the policy, training, evaluation, report and trace code. Evaluation stops if a byte changed.
5. **Paired evaluation**: every planner plays the same campaigns (line x campaign seeds 11, 12, 13: same drugs,
   same plate shuffle). Paired 95% intervals resample the 60 fresh lines; each policy seed is listed.

## Result (frozen evaluation, 4 Dec 2026)

On the 60 fresh lines, with one frozen prediction function for every planner (`rl/out/results/RESULTS.md`):

- **More training compute helped.** 4,096 episodes beat 256 for all 3 policy seeds: +0.069 played
  deterministically (95% interval +0.057 to +0.080) and +0.031 sampled (+0.026 to +0.035). Played
  deterministically, the 256-episode policies scored below the untrained ones, so part of that gap is the low
  budget getting worse before it got better. Deterministic scores flattened between 1,024 and 4,096 episodes
  (0.305 and 0.305).
- **The best scripted planner still wins.** The high-budget policy edged past the fixed baseline (+0.007,
  +0.003 to +0.011; per seed +0.013, +0.000, +0.009) and stayed below rule v2's planner (-0.011, -0.014 to
  -0.008; every seed below).
- The same pattern holds on v0's 20 previously inspected lines.
- Harness check: v0's rules with v0's full pool on v0's lines reproduce v0's published 0.150, 0.154 and 0.216.
- One decision, explained and replayed: `rl/out/results/trace.txt`.

## Run

CPU only, about 40 minutes on a 10-core laptop. Needs `data/prism_reps.npz` (see the main README:
`pilot/fetch.py` and `pilot/prepare.py`).

    bash rl/run_all.sh /tmp/rl-rerun

This reruns the checks, training (3 seeds in parallel), freeze, evaluation, report and trace into a new folder.
The committed run is in `rl/out/`: `results/RESULTS.md`, `results/summary.json`, `results/eval_campaigns.csv`
(one row per policy and campaign), `results/trace.txt`, and `runs/seed*/` (checkpoints, `train_log.csv`,
`meta.json`).

## Files

- `rl/splits.py`, `rl/frozen/`: the frozen split and grader hashes
- `rl/common.py`: the training-only reference pool, shared helpers
- `rl/policy.py`: features, the network, Plackett-Luce sampling and its gradient
- `rl/train.py`: REINFORCE training
- `rl/freeze.py`, `rl/evaluate.py`, `rl/report.py`, `rl/trace.py`: freeze, frozen evaluation, summary, one
  decision trace
- `rl/check_policy.py`: gradient checks (finite differences), the action interface, split and pool checks
