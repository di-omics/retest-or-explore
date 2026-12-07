# Retest or explore

Does reinforcement learning (RL) with a lab in the loop choose experiments better as it trains longer? Here the
lab is a replay of real measurements: a public drug screen (PRISM Repurposing, 19Q4) read on 3 replicate plates,
so that every repeat and every new test returns a reading that really happened, and every choice is scored
against a third plate that no choice can see. No new experiment runs. The same question on the physical side, a
simulated Hamilton STARlet with transfer errors, is [star-assay-bench](https://github.com/di-omics/star-assay-bench).

The choice in every campaign: when a lab agent sees a surprising reading, should it spend the next well
repeating the measurement or testing something new?

| Part | Result (same campaigns and 384-well budget for every planner in a part) |
|---|---|
| [v0](#results): 1 fixed baseline and 1 coding agent's rules, on 20 held-out cell lines | The agent's revised rule scored 0.216, against 0.154 for the fixed baseline. |
| [RL pilot](#rl-pilot): a small policy trained to 4,096 episodes, scored on 60 new lines | 0.305: just above the fixed baseline (0.298), below the agent's rule v2 planner (0.316). |
| [Scaling RL](#scaling-rl): the pilot's policy design, retrained from scratch (4 seeds, 275 training lines) up to 16,384 episodes, scored on 80 lines never used for testing before | 0.305, up from 0.299 at 4,096 episodes in the same runs and still rising; above never retest (0.282) and the fixed baseline (0.293), below rule v2's planner (0.313). |
| [Where RL loses](#where-rl-loses): rule v2's planner and the scaling run's 4 RL policies at 16,384 episodes, replayed on its 80 test lines with each campaign's 4 plates of 96 wells split between them (no training, no new data) | RL's choices on plates 3 and 4 account for 0.0067 of its final 0.0078 gap to rule v2's planner, those on plates 1 and 2 for 0.0011. |

The first 3 parts use different test lines and priors, so compare scores within a part, not across parts. The last
part, designed after the scaling results, reuses the scaling run's campaigns and splits its gap.

v0 is a small replay benchmark for that choice: 1 dataset, 1 fixed baseline, 1 agent run. The RL pilot and the
scaling run came later and are not part of v0; they train a small policy for the same choice on the same data. The
last part replays the scaling run's saved policies to find where RL loses; it trains nothing.

## Results

20 cell lines that no rule was tuned on, 3 campaigns each, the same 384-well budget for every rule. A campaign is 1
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

## Scaling RL

Does the pilot's policy design keep improving with more training, and does it catch the strongest scripted planner?
The pilot's network and training method, retrained from scratch: 4 seeds trained to 0, 64, 256, 1,024, 4,096 and
16,384 episodes on 275 training cell lines, then scored on 80 test lines (3 campaigns each, 240 in all), drawn from
the pilot's training lines that v0 never inspected and that were never test lines before; no policy scored here was
trained on them. The test lines, the analysis plan, a prespecified error level and the hashes of every file that
defines the campaigns, the planners and the training were frozen before any training (`scaling/frozen/`, commit
3ad44ed). The code that plays the test lines was hashed before any test line was played, and each trained
checkpoint before it played one (`scaling/out/frozen_policies.json`); every evaluation checks those hashes first.
Every planner's wells go through rule v2's estimator, and the score after 384 wells is v0's score: the share of the
prior's error that screening removes.

| Planner | Score after 384 wells (95% interval) |
|---|---|
| Never retest (fixed sampling): each drug once, in library order | 0.282 (0.247 to 0.319) |
| Fixed baseline (standard repeat rule): retest a reading more than 2 noise SDs from its prior | 0.293 (0.257 to 0.328) |
| RL, untrained | 0.281 (0.245 to 0.318) |
| RL, 64 episodes | 0.257 (0.206 to 0.305) |
| RL, 256 episodes | 0.271 (0.233 to 0.311) |
| RL, 1,024 episodes | 0.291 (0.256 to 0.327) |
| RL, 4,096 episodes | 0.299 (0.264 to 0.335) |
| RL, 16,384 episodes | 0.305 (0.270 to 0.339) |
| Rule v2's planner (written by the coding agent in v0) | 0.313 (0.278 to 0.347) |

RL rows are the mean of 4 seeds; each plate is filled with its 96 top-scoring wells (no sampling).

- **More training kept helping, by smaller steps.** From 1,024 episodes on, the mean score rose at each larger
  budget, and 16,384 episodes beat 4,096 by 0.0060 (95% interval 0.0005 to 0.0134): by the plan's frozen rule,
  no plateau was reached. Small budgets did not help: 64 and 256 episodes scored below the untrained policy
  (0.257 and 0.271 against 0.281), within the noise.
- **It beat both simple rules, but not rule v2's planner.** At 16,384 episodes RL beat never retest by 0.0225
  (0.0156 to 0.0290) and the fixed baseline by 0.0123 (0.0071 to 0.0171), and stayed 0.0078 below rule v2's
  planner (0.0044 to 0.0115), the winner by the frozen rule.
- **Wells to a prespecified error level** (a score of 0.269, what never retest reaches with all 384 wells on the
  training lines; interpolated between plate ends): rule v2's planner 212 (95% interval 125 to 336), RL at 16,384
  episodes 253 (167 to 379), never retest 336 (228 to more than 384). The intervals overlap.

Limits: the pilot's (1 dataset, 1 small network, 1 set of training settings, replayed historical readings with at
most 1 repeat per drug, no new experiment, and [v0's data limits](#limits-of-v0)), with 4 seeds and about 125 CPU
minutes of training per seed at the largest budget. Every budget is a checkpoint of the same 4 runs. The shared
estimator is rule v2's: its planner was written with it and RL was trained through it, while the 2 simple planners
were not built for it. The intervals resample the test lines, and for RL means also the seeds. [Design, plan and
rerun](scaling/README.md), [full results](scaling/out/results/RESULTS.md).

## Where RL loses

Where in a campaign does RL at 16,384 episodes fall behind rule v2's planner? The scaling run's 4 saved policies and
rule v2's planner replay the scaling run's 240 test campaigns with each of the 4 plates planned by one or the other,
in all 16 combinations, with no training and no new data. Rule v2's estimator makes every prediction, as in the
scaling run, so only the choice of wells differs. This analysis was not in the scaling run's frozen plan: it was
designed after those results, on the same 80 test lines, and its intervals are not adjusted for its many
comparisons.

| Plate (96 wells each) | Part of RL's gap to rule v2's planner at 384 wells (95% interval) | Share of the gap |
|---|---|---|
| 1 | 0.0002 (-0.0001 to 0.0006) | 3% |
| 2 | 0.0009 (0.0001 to 0.0018) | 11% |
| 3 | 0.0027 (0.0015 to 0.0040) | 35% |
| 4 | 0.0040 (0.0022 to 0.0058) | 51% |
| All 4 | 0.0078 (0.0044 to 0.0115) | 100% |

A plate's part is the rise in the final score when rule v2's planner instead of RL plans that plate, averaged over
every order of handing the 4 plates over (a Shapley split). The parts add up to the gap, which is the scaling run's.

- **Most of the gap comes from plates 3 and 4:** 0.0067 (0.0039 to 0.0096), more than from plates 1 and 2 in all 4
  policies. RL trails most after plate 1 (0.0285 at 96 wells), but its plate 1 choices account for only 0.0002 of
  the final gap.
- **The last plate on its own.** When rule v2's planner plans only the last plate of RL's campaigns, the score rises
  by 0.0052 (0.0022 to 0.0085), for all 4 policies and in 68 of the 80 test lines. After rule v2's first 3 plates,
  the same swap is worth 0.0034 (0.0016 to 0.0053); the table's 0.0040 for plate 4 averages over every order of
  handing the plates over. Swapping only RL's first plate moves the final score by 0.0003 (-0.0005 to 0.0011).
- **Which drugs.** On the last plate of RL's campaigns the 2 planners pick different drugs for about 40 of the 96
  wells. RL spends them on drugs with more plate-to-plate noise and stronger effects on other lines; rule v2's
  repeats and new tests add more to the score. That is an association, not a cause.

Limits: the scaling run's, with 1 well budget (384 wells) and the 4 saved policies; the swap runs are diagnostics,
not a new planner. [Method and rerun](where_rl_loses/README.md), [full results](where_rl_loses/RESULTS.md) (in
percent there: 0.78 points = 0.0078).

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

`bash scaling/run_all.sh /tmp/scaling-rerun` reruns the scaling run the same way, after the same 4 commands
([details](scaling/README.md#run-it)): about 3 hours on the same laptop, most of it training 4 seeds to 16,384
episodes.

`bash where_rl_loses/run_all.sh` reruns the analysis of where RL loses, after the same 4 commands
([details](where_rl_loses/README.md#run-it)): about 1.5 hours on the same laptop, with no training. Unlike the 2
scripts above, it takes no output folder; its only argument is the number of worker processes for its 2 long
replay steps (default 6). It rewrites the committed `where_rl_loses/out/*.json` and `where_rl_loses/RESULTS.md` in
place, and a rerun should change only their wall-clock fields.

## Layout

`pilot/` holds v0; the RL pilot is in `rl/`, the scaling run in `scaling/`, and the analysis of where RL loses in
`where_rl_loses/`.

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
- `scaling/`: the scaling run. `scaling/frozen/` holds the test split and the analysis plan, frozen before any
  training; the rest is training, a staged freeze of the policies, plate-by-plate evaluation, the report, and the
  committed run in `scaling/out/` ([README](scaling/README.md))
- `where_rl_loses/`: replays of rule v2 and the scaling run's saved policies with the 4 plates split between them,
  the checks, the intervals, and the report built from them ([README](where_rl_loses/README.md),
  [results](where_rl_loses/RESULTS.md))
