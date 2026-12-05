# Retest or explore

When a lab agent sees a surprising reading, should it spend the next well repeating the measurement or testing
something new? This is a small replay benchmark for that choice, built on a public drug screen (PRISM
Repurposing, 19Q4) read on 3 replicate plates. This is v0: 1 dataset, 1 fixed baseline, 1 agent run. A later
[reinforcement learning (RL) pilot](#rl-pilot), not part of v0, trains a small policy for the same choice on the
same data.

## Results

20 cell lines that no rule was tuned on, 3 campaigns each, the same 384 wells for every rule. A campaign is 1
simulated screen of 384 wells on 1 cell line. The score is the share of squared prediction error, against a
held-out third plate, that screening removes ([formula](#the-score)): 0 means no better than not screening.

| Rule | Score |
|---|---|
| Prior only: screen nothing | 0 |
| Never retest: each drug once, in library order | 0.150 |
| Fixed baseline: retest every surprise | 0.154 |
| Agent rule v1, written before seeing any data | 0.200 |
| Agent rule v2, revised after 1 cell line | 0.216 |
| Reference rule: wells by expected gain, shared mechanisms | 0.193 |
| Ceiling: each drug's true effect known | 0.370 |

The fixed baseline scored 0.154, against 0.150 for never retesting. The agent's first rule beat the baseline in
85% of the 60 campaigns, and its revised rule scored 0.015 higher (95% interval over lines 0.006 to 0.025). Most
of the gap to the ceiling is still open.

Each rule here picks the wells and also makes its own predictions, so these scores mix the 2. The
[RL pilot](#rl-pilot) separates them.

## The data

PRISM Repurposing primary screen, release 19Q4 (Broad Institute;
[figshare](https://doi.org/10.6084/m9.figshare.9393293.v4); Corsello et al., Nature Cancer 2020): 4,147 drugs at
2.5 uM on 578 cancer cell lines, each pair read on 3 replicate plates. The readout is viability as log2 fold change
versus DMSO; negative means cells were killed. The benchmark keeps the 71% of pairs with a reading on all 3
plates.

Because the 3 plates are separate reads of the same pair, both choices replay measurements that really
happened. In each campaign a drug's 3 plates are shuffled into plate A (shown the first time the drug is tested),
plate B (shown only if it is repeated) and plate C (never shown; used only for scoring).

## A campaign

- **Cell line**: one the agent has not seen; only its tissue is named.
- **Library**: 384 drugs, drawn from those that strongly kill (log2 fold change below -1) at least 5% of the other
  lines.
- **Budget**: 4 plates of 96 wells, run one at a time; the agent sees each plate before planning the next. Every
  well is a new drug or a repeat, and a drug can be read at most twice.
- **Known in advance**: each drug's name and mechanism and, from the other 577 lines, its median effect (the
  prior), how much it varies between lines, and its plate-to-plate noise.
- **Output**: a predicted effect for all 384 drugs.

## The score

    score = 1 - MSE(predictions, plate C) / MSE(prior, plate C)

over all 384 drugs, pooled over campaigns: after spending the wells, how much closer are you to a replicate plate
you never saw than before screening? The ceiling stays below 1 because plate C is itself noisy.

**Fixed baseline** (`agent_work/rule_baseline.py`), a simple retest rule: test drugs in library order;
before adding new drugs to a plate, repeat every reading more than 2 noise SDs from its prior; report each drug's
readings shrunk toward its prior.

## Worked example

Melanoma line IGR-37, after the first plate. Encorafenib (LGX818, a RAF inhibitor) barely touches most lines
(prior +0.14), but plate A reads -2.44, 4.7 noise SDs below the prior. The current estimate is -1.55. Plate C,
which no choice can see, reads -2.12.

| Next well | It reads | Encorafenib estimate | Error on the 3 drugs |
|---|---|---|---|
| Repeat encorafenib (plate B) | -2.96 | -1.55 to -2.11 | 2.59 to 1.83 |
| Test another RAF inhibitor, CEP-32496 | -1.07 | -1.55 to -1.55 | 2.59 to 2.58 |
| Test the next new drug, BAY-11-7082 | -2.09 | -1.55 to -1.55 | 2.59 to 2.38 |

Here repeating wins. Elsewhere the same choice goes the other way: on neuroblastoma line NB-1 a surprising
alectinib reading was best left alone and the well spent on a new drug, and on Ewing sarcoma line TC-32 a
surprising nutlin-3 reading was best checked by testing a second MDM2 inhibitor. No fixed rule is right every
time, which is what the benchmark measures.

Error is the summed squared difference from plate C over the 3 drugs in the table. Estimates come from the
reference model, which shrinks readings toward the prior and shares evidence between drugs with the same
mechanism.

## The self-improvement test

1. A coding agent (Claude Opus 5.5) wrote rule v1 from `agent_work/TASK.md` alone, before running anything.
2. It played 1 campaign on gastric line IM-95, then saw its score, the baseline's and that campaign's plate C.
3. It wrote rule v2 and `agent_work/lessons.md`.
4. Both rules then played the 20 fresh lines, which it never saw.

What it changed after 1 line: fewer wells for drugs that kill every line or none, evidence shared between drugs
with the same mechanism, and a fitted estimate of how sensitive the line is overall.

## Limits of v0

- 1 agent run, 1 dev line, 1 model: an early result, not a ranking.
- The 3 plates are separate assay plates from the same compound plate and cell pool, so they measure assay noise,
  not batch-to-batch variation in drugs or cells.
- The task allows up to 5 more dev runs while revising. The agent spent 2 of them on probes that read every drug's
  second plate (`agent_work/probe_harvest_a.py` and `_b.py`), then refit its model offline. Scoring is on lines it
  never saw, but the next version should limit what reruns reveal.
- The dataset page lists no license. The data are not in this repo; check the source's terms before reusing them.

## RL pilot

Does more reinforcement learning (RL) training compute help a small policy choose between a repeat and a new
drug? This pilot is separate from v0 and reuses its campaign and score. A network with 256 parameters scores
every candidate well (a new drug or a first repeat), and the 96 top-scoring wells fill each plate. It was trained
by REINFORCE on campaigns drawn from 295 training cell lines, with checkpoints at 0, 256, 1,024 and 4,096 training
episodes (0, 8, 32 and 128 gradient updates) for each of 3 seeds; 1 episode is 1 play of a simulated campaign,
and each campaign is played 4 times. It was then scored on 60 new cell lines (none of v0's 20), 3 campaigns each:
v0 never ran a rule on them or printed their readings. The split of cell lines, the scoring code and the fixed
rules were frozen by hash before any training, and the trained policies before they were scored (`rl/frozen/`,
`rl/out/frozen_policies.json`).

A rule has 2 parts: a planner that picks the wells and an estimator that turns the readings into predictions.
Here every planner's wells go through the same frozen estimator (rule v2's), so only the choice of wells differs.

| Planner | Score on the 60 new lines |
|---|---|
| Never retest | 0.285 |
| Fixed baseline: retest every surprise | 0.298 |
| Learned policy, untrained (0 episodes) | 0.279 |
| Learned policy, 256 episodes | 0.236 |
| Learned policy, 1,024 episodes | 0.305 |
| Learned policy, 4,096 episodes | 0.305 |
| Rule v2's planner (written by the coding agent in v0) | 0.316 |

Scores are pooled over the 180 campaigns, as in v0. Learned scores are the mean of the 3 seeds, with each plate
filled by the 96 top scores (no sampling).

- **More training helped, after an early dip.** 4,096 episodes beat 256 on all 3 seeds: +0.069 (per seed +0.132,
  +0.042, +0.032; 95% interval over lines +0.057 to +0.080). Most of that gap is a dip: after 256 episodes (8
  gradient updates) the policies averaged 0.236, below the untrained 0.279 (2 of the 3 seeds). Against no
  training, 4,096 episodes gained +0.026 (per seed +0.035, +0.001, +0.041). Scores were flat between 1,024 and
  4,096 episodes; with wells sampled as in training there was no dip and scores kept rising (0.275, 0.276, 0.289,
  0.307).
- **Rule v2's planner still wins.** The 4,096-episode policy edged past the fixed baseline on average (+0.007,
  95% interval over lines +0.003 to +0.011; per seed +0.013, +0.000, +0.009) and stayed below rule v2's planner
  (-0.011, -0.014 to -0.008; every seed below).
- **The policies did not settle on 1 retest rule.** At 1,024 episodes 2 of the 3 read 192 drugs twice each in 354
  of their 360 campaigns, whatever the readings, and scored 0.302 and 0.306
  (`rl/out/results/eval_campaigns.csv`). A high score here does not show that a policy learned when to retest.
- **The fixed baseline's small edge in v0 did not hold on the new lines.** Scored as in v0, with each rule's own
  estimator, it fell below never retest there (0.221 against 0.227). Through the shared estimator it scored
  higher (0.298 against 0.285).

Do not compare these scores with the v0 table above: there each rule used its own estimator, on v0's 20 lines,
with priors from the other 577 lines; here the priors and the drug library come from the 295 training lines only.
Rule v2 itself scores 0.216 in v0, 0.223 on the same 20 lines under these priors, and 0.316 on the 60 new lines.

Limits: 1 dataset, 1 small network, 1 set of training settings, 2 budgets taken from the same runs, 3 seeds and
about 30 CPU minutes of training per seed. The intervals resample the 60 lines and keep the 3 trained policies
fixed, so they do not cover the spread between seeds. The shared estimator belongs to rule v2: its planner was
written with it and the learned policy was trained through it, while the 2 simple planners were not built for
it. Like v0, the pilot replays historical readings, with at most 1 repeat per drug; no new experiment was run,
and the data limits listed for v0 apply here too. [Design, protocol and rerun](rl/README.md),
[full results](rl/out/results/RESULTS.md).

## Run

Python 3.12 with numpy and pandas. The comparison takes about 5 minutes on a laptop.

    uv venv .venv --python 3.12
    uv pip install --python .venv/bin/python -r requirements.txt
    .venv/bin/python pilot/fetch.py
    .venv/bin/python pilot/prepare.py data/raw/prism19q4 data/prism_reps.npz
    .venv/bin/python -m pilot.compare_paired agent_work/rule_baseline.py pilot/rule_screen_once.py agent_work/rule_v1.py agent_work/rule_v2.py pilot/ref_rule.py
    .venv/bin/python -m pilot.worked_example IGR37_SKIN LGX818

`fetch.py` downloads about 118 MB from figshare and checks each file's checksum.

After the first 4 commands above, `bash rl/run_all.sh /tmp/rl-rerun` reruns the RL pilot
([details](rl/README.md#run)). It uses `.venv/bin/python`, is CPU only, and writes only to that folder and a cache
in `data/`. Name a new folder each time: with none, the script trains over the committed run in `rl/out/` and
then stops. The committed run took about 100 minutes on a 10-core laptop: 32 of training (3 seeds in parallel),
then 67 of evaluation on 6 workers. The evaluation is about 50 minutes of CPU work, so a machine with idle cores
should finish sooner. The committed RL results were produced with Python 3.12.13, numpy 2.5.5 and pandas 3.1.2;
`requirements.txt` does not pin them.

## Layout

`pilot/` holds v0; the RL pilot is in `rl/`.

- `pilot/fetch.py`, `pilot/prepare.py`: download the screen and build the replicate array
- `pilot/env.py`: the campaign (plates A, B and C), what the agent sees, and the score
- `pilot/policies.py`, `pilot/rule_screen_once.py`: simple comparison rules
- `pilot/reference.py`, `pilot/ref_rule.py`: the reference rule, never shown to the agent
- `pilot/splits.py`: the dev line and the 20 fresh lines
- `pilot/compare_paired.py`, `pilot/judge_fresh.py`: scoring on the fresh lines
- `pilot/worked_example.py`, `pilot/find_examples.py`: the worked example and how it was found
- `pilot/simulate.py`: simple rules on 40 random lines
- `agent_work/`: what the agent saw (`TASK.md`, `rule_baseline.py`, `run_campaign.py`) and what it wrote
  (`rule_v1.py`, `rule_v2.py`, `lessons.md`, `probe_harvest_a.py`, `probe_harvest_b.py`); its scratch analysis
  files are left out
- `rl/`: the RL pilot. `rl/frozen/` holds the frozen split and the hashes of the scoring code; the rest is the
  policy, training, evaluation, and the committed run in `rl/out/` with its console logs (`eval_log.txt`,
  `train_seed*.txt`; a rerun prints these to the screen) ([README](rl/README.md))
