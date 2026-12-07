# Where RL loses to rule v2

The scaling run's 4 RL policies at 16,384 training episodes against rule v2's planner, replayed on the scaling run's 240 test campaigns with the 4 plates split between the 2 planners. Historical PRISM readings are replayed; no experiment ran and nothing was trained. This analysis was not in the scaling run's frozen plan: it was designed after those results, on the same 80 test lines, and its intervals are not adjusted for its many comparisons. Built by `report.py` from the JSON files in `out/` ([method and rerun](README.md)).

**RL loses to rule v2 in the endgame: most of the gap comes from plates 3 and 4, little from plate 1.** At 384 wells it trails rule v2 by 0.78 points (30.49% against 31.27%; 95% interval 0.44 to 1.15). Split over the 4 plates (section 1), plates 3 and 4 carry 0.67 of those points, plate 2 0.09 and plate 1 0.02. From the same state, RL's last-plate choices are worse than rule v2's by 0.34 to 0.52 points, depending on whose first 3 plates came before. RL trails most right after the first plate (2.85 points), but its first-plate choices account for only 0.02 points of the final gap.

On the last plate the 2 planners pick different drugs for about 40 of the 96 wells. After RL's 3 plates, the 0.52-point last-plate gap sits in drugs rule v2 uses there and RL does not: second readings (+0.40 points) and first tests (+0.31), partly offset by RL's own picks (-0.34), plus +0.15 on drugs neither planner reads there (the estimator refits on every reading). RL's picks run to drugs with more plate-to-plate noise and stronger effects on other lines.

**What is measured.** A campaign is 1 cell line and 384 drugs, read in 4 plates of 96 wells; each well is a drug's first test or its second reading. Rule v2 (here, its planner) is the strongest scripted planner, written by the coding agent in v0, the benchmark's first round: it scores each possible well by how much the reading should improve the predictions. RL is the scaling run's small learned planner: 4 policies (seeds 0 to 3), each trained for 16,384 episodes (simulated campaigns on 275 training lines), choosing wells by sampling and rewarded only for the campaign's final score; here, as in the scaling run's evaluation, each plays its 96 top-scoring wells per plate. After each plate the same estimator, rule v2's, predicts all 384 drugs, so only the choice of wells differs. The score is the share of the prior's error that screening removes: the percent cut in squared error against a held-out replicate plate, compared with predicting each drug by its median effect on other cell lines. It is written here in percent, as in the scaling run's [RESULTS.md](../scaling/out/results/RESULTS.md) (the main README writes 0.305 for RL and 0.313 for rule v2), and 1 point is 1 percentage point. Intervals follow the scaling run's own rule: 4,000 draws that resample the 80 test lines (each with its 3 campaigns) and the 4 policies; it reproduces the scaling run's interval for the gap. For scale, never retesting reaches 28.23%, and RL's gap to rule v2 was 1.38 points at 4,096 training episodes.

## 1. Each plate's part of the gap

Each plate's part of the 0.78-point gap: the rise in the final score when rule v2 instead of RL plans that plate, averaged over all 24 orders in which the 4 plates could be handed from RL to rule v2 one at a time (a Shapley split, computed from all 16 assignments in section 3). The 4 parts add up to the gap.

| Plate | Points | 95% interval | Share | By policy (seeds 0 to 3) |
|---|---|---|---|---|
| Plate 1 | 0.02 | -0.01 to +0.06 | 3% | 0.05, 0.03, 0.01, -0.01 |
| Plate 2 | 0.09 | 0.01 to 0.18 | 11% | 0.07, 0.20, 0.05, 0.03 |
| Plate 3 | 0.27 | 0.15 to 0.40 | 35% | 0.32, 0.39, 0.15, 0.24 |
| Plate 4 | 0.40 | 0.22 to 0.58 | 51% | 0.43, 0.57, 0.20, 0.39 |
| Plates 1 and 2 | 0.11 | 0.01 to 0.22 | 14% | 0.12, 0.23, 0.07, 0.02 |
| **Plates 3 and 4** | **0.67** | **0.39 to 0.96** | **86%** | **0.75, 0.96, 0.35, 0.63** |
| All 4 plates: the gap | 0.78 | 0.44 to 1.15 | 100% | 0.87, 1.20, 0.42, 0.65 |

In every policy plates 3 and 4 carry more of the gap than plates 1 and 2 (0.35 to 0.96 points against 0.02 to 0.23).

## 2. Handing over one plate at a time

Plates handed over from the last plate back: plate 4 alone, then plate 3 as well, and so on. "Gained when rule v2 takes over": points gained when rule v2 also plans that plate of RL's campaigns. "Lost when RL takes over": points lost when RL also plans that plate of rule v2's campaigns.

| Plate handed over | Gained when rule v2 takes over | 95% interval | Lost when RL takes over | 95% interval |
|---|---|---|---|---|
| Plate 4 | 0.52 | 0.22 to 0.85 | 0.34 | 0.16 to 0.53 |
| Plate 3 | 0.20 | 0.06 to 0.35 | 0.27 | 0.08 to 0.47 |
| Plate 2 | 0.04 | -0.06 to +0.14 | 0.14 | -0.01 to +0.34 |
| Plate 1 | 0.03 | -0.03 to +0.09 | 0.03 | -0.05 to +0.11 |

The first pair of columns is the cleaner test: rule v2 computes its choice from whatever state it is given, so it plans RL's campaigns as it would its own, while in the second pair RL plans from states of rule v2's campaigns, which its training never targeted. The 2 orders put the last plate at 0.52 and 0.34 points; their difference (0.18, interval -0.15 to +0.53) is within the noise. Either way the last plate matters more than the first: rule v2 planning only RL's last plate gains 0.49 points more than planning only its first (interval 0.18 to 0.82), and more in all 4 policies.

## 3. All 16 assignments

Every way to give the 4 plates to the 2 planners, on the same 240 campaigns (80 test lines x 3), with the same readings and the same estimator. Score at 384 wells and its difference from rule v2 on every plate, best first.

| Plate 1 | Plate 2 | Plate 3 | Plate 4 | Score | vs rule v2 | 95% interval |
|---|---|---|---|---|---|---|
| **Rule v2** | **Rule v2** | **Rule v2** | **Rule v2** | **31.27%** |  |  |
| RL | Rule v2 | Rule v2 | Rule v2 | 31.24% | -0.03 | -0.09 to +0.03 |
| RL | RL | Rule v2 | Rule v2 | 31.20% | -0.07 | -0.17 to +0.04 |
| Rule v2 | RL | Rule v2 | Rule v2 | 31.16% | -0.11 | -0.21 to -0.01 |
| Rule v2 | Rule v2 | RL | Rule v2 | 31.08% | -0.19 | -0.34 to -0.04 |
| RL | Rule v2 | RL | Rule v2 | 31.05% | -0.22 | -0.35 to -0.08 |
| Rule v2 | RL | RL | Rule v2 | 31.05% | -0.22 | -0.36 to -0.08 |
| RL | RL | RL | Rule v2 | 31.00% | -0.27 | -0.42 to -0.11 |
| Rule v2 | RL | Rule v2 | RL | 30.95% | -0.32 | -0.48 to -0.15 |
| Rule v2 | Rule v2 | Rule v2 | RL | 30.93% | -0.34 | -0.53 to -0.16 |
| RL | Rule v2 | Rule v2 | RL | 30.92% | -0.35 | -0.54 to -0.17 |
| RL | RL | Rule v2 | RL | 30.91% | -0.36 | -0.53 to -0.20 |
| Rule v2 | Rule v2 | RL | RL | 30.66% | -0.61 | -0.84 to -0.37 |
| RL | Rule v2 | RL | RL | 30.65% | -0.62 | -0.86 to -0.37 |
| Rule v2 | RL | RL | RL | 30.51% | -0.76 | -1.10 to -0.43 |
| **RL** | **RL** | **RL** | **RL** | **30.49%** | **-0.78** | **-1.15 to -0.44** |

RL rows are the mean of the 4 policies. Whenever rule v2 plans plates 3 and 4, the score is within 0.11 points of rule v2's; whenever RL plans them, it is at least 0.61 points behind.

## 4. The last plate, after the same first 3 plates

| Plate 4 (96 wells) | Second readings | First tests | Same drug in both |
|---|---|---|---|
| Rule v2's first 3 plates, rule v2 plans plate 4 | 84.5 | 11.5 |  |
| Rule v2's first 3 plates, RL plans plate 4 | 62.4 | 33.6 | 53.8 |
| RL's first 3 plates, rule v2 plans plate 4 | 63.9 | 32.1 |  |
| RL's first 3 plates, RL plans plate 4 | 60.4 | 35.6 | 56.3 |

Wells per campaign, mean of the 4 policies. After RL's 3 plates both planners split plate 4 about the same way; they differ in which drugs they pick.

From RL's state after 3 plates (score 28.27%), RL's own last plate adds 2.21 points and rule v2's would add 2.73. From rule v2's state (score 29.57%), rule v2's last plate adds 1.70 and RL's would add 1.35.

Where the 0.52 points of that last-plate gap sit, after RL's 3 plates:

| Drug on plate 4 | Drugs per campaign | Points |
|---|---|---|
| Second reading by rule v2, not RL | 26.9 | +0.40 |
| First test by rule v2, not RL | 12.7 | +0.31 |
| Second reading by RL, not rule v2 | 23.5 | -0.19 |
| First test by RL, not rule v2 | 16.2 | -0.15 |
| Used by neither on plate 4 | 248.3 | +0.15 |
| Used the same way by both | 56.3 | +0.01 |
| **All drugs** | **384** | **+0.52** |

Positive points favour rule v2; the points and the drug counts add up to the totals, up to rounding. Net of each other's picks, rule v2's last plate gains 0.21 points on second readings, 0.16 on first tests and 0.15 on drugs neither planner reads there. Those still move because the estimator refits its model of the cell line on every reading, so this is an attribution, not a causal split. After rule v2's 3 plates the second readings carry that state's 0.34-point gap: +0.33 net of RL's own second readings (+0.45 gross), against -0.05 for first tests, since rule v2 makes few first tests there (11.5 of 96 wells).

What separates those drugs, after RL's 3 plates:

| Drug on plate 4 | Drugs per campaign | Plate noise SD | Effect on other lines | First reading, noise SDs from that effect |
|---|---|---|---|---|
| Second reading by rule v2, not RL | 26.9 | 0.75 | -0.91 | 0.94 |
| Second reading by RL, not rule v2 | 23.5 | 1.03 | -2.16 | 1.04 |
| First test by rule v2, not RL | 12.7 | 0.58 | -0.34 |  |
| First test by RL, not rule v2 | 16.2 | 1.00 | -2.18 |  |
| All drugs in the library | 384 | 0.79 | -1.08 |  |

Effect on other lines: the mean, over these drugs, of each drug's median log fold change on the other cell lines (more negative kills more). The last column applies to second readings only.

In all 4 policies, the drugs RL reads a second time instead of rule v2's picks have more plate noise and stronger effects, and RL's first tests are noisier than rule v2's. After rule v2's 3 plates the second readings show the same pattern (noise SD 0.92 against 0.72; effect -1.73 against -0.78). How far the first reading sat from the drug's usual effect barely differs (1.04 against 0.94 noise SDs, and 1 policy reverses it). This is an association: the score shows rule v2's picks do better, not why. RL sees 14 inputs per drug, among them its prior, plate noise, between-line spread and first reading, evidence from drugs with the same mechanism, the line's overall surprise and the plate number, but not rule v2's computed value of a reading. By that value, RL's last plate is worth 73% of rule v2's own; that measure comes from rule v2's model, so it favours rule v2.

## 5. The first plate: RL is behind early, and little of it carries to the end

| Wells | Rule v2 | RL | Gap | 95% interval |
|---|---|---|---|---|
| 96 | 22.47% | 19.62% | 2.85 | 1.75 to 4.26 |
| 192 | 26.24% | 24.61% | 1.63 | 0.40 to 3.54 |
| 288 | 29.57% | 28.27% | 1.30 | 0.74 to 1.95 |
| 384 | 31.27% | 30.49% | 0.78 | 0.44 to 1.15 |

After 96 wells RL is 2.85 points behind, its largest gap. Little of that carries to 384 wells: plate 1's part of the final gap is 0.02 points (interval -0.01 to +0.06), and rule v2 planning only the first plate of RL's campaigns moves the final score by 0.03 (interval -0.05 to +0.11). On average 74 of the 96 first drugs are the same (66 to 79 by policy), and by 384 wells 88% of drugs have the same tested or untested status under both planners. Most of the early gap (2.12 of 2.85 points) sits in drugs neither planner has tested yet. Rule v2's first picks have stronger effects on other lines (-1.50 against -1.08 for RL, which is the library average), and in rule v2's model such drugs carry the most information about how sensitive the line is overall, an estimate that moves the predictions for every untested drug. RL is rewarded only for the final score, so being behind earlier costs it nothing in training.

## 6. Every policy, most lines

Rule v2 planning only the last plate raises each of the 4 policies' scores, by 0.50, 0.98, 0.19, 0.40 points. Across the 80 test lines it helps in 68; the other way round, RL planning only the last plate of rule v2's campaigns raises the score in only 27 of the 80. The policy closest to rule v2 (seed 2, 0.42 points behind) shows the same pattern: plates 3 and 4 carry 0.35 points of its gap.

## 7. What training changed

| Planner (RL: training episodes) | Second readings, plate 2 | Plate 3 | Plate 4 | Score |
|---|---|---|---|---|
| RL, untrained | 80 | 20 | 80 | 28.10% |
| RL, 64 | 73 | 19 | 65 | 25.73% |
| RL, 256 | 58 | 26 | 63 | 27.14% |
| RL, 1,024 | 68 | 17 | 78 | 29.06% |
| RL, 4,096 | 54 | 35 | 56 | 29.89% |
| **RL, 16,384** | **34** | **47** | **60** | **30.49%** |
| **Rule v2** | **0** | **72** | **85** | **31.27%** |
| Fixed baseline: retest beyond 2 noise SDs | 12 | 11 | 11 | 29.25% |
| Never retest | 0 | 0 | 0 | 28.23% |

From the scaling run's per-plate results for every saved checkpoint, on the same 240 test campaigns: wells per campaign, and for RL the mean of the 4 policies. No second reading is possible on plate 1.

Training moved RL's second readings later on average (80 per campaign on plate 2 untrained, 34 at 16,384; rule v2 makes none there), though not steadily and not in every policy. On the last plate all 4 trained policies end at 56 to 63 second readings, against 85 for rule v2. RL was still improving when training stopped: its gap to rule v2 was 1.38 points at 4,096 episodes and 0.78 at 16,384. Whether it keeps closing with more training was not tested.

## 8. What it suggests (hypotheses for a next run, not results)

- The open problem is the endgame: which drugs get the last wells, as second readings or as first tests. That is the retest or explore decision itself. RL's last-plate picks differ from rule v2's on about 40 of 96 wells, and rule v2's score better.
- A next RL run needs no new data: give the policy rule v2's value of each well as an input, so it learns corrections to the rule instead of the whole decision, then repeat this split. If that works, the plate 3 and 4 shares in section 1 should move toward 0. Such a run should be scored on new test lines, since this analysis has looked at these 80 in detail.
- For a lab in the loop: in this replay the end of a campaign is where the choice of what to read again, or read for the first time, matters most for RL's final gap to rule v2. Acting on that in a real lab needs quick re-tests of chosen drugs (cherry-picked plates) and a model that values each well; the replay assumes both.

## How this was checked

- No training and no new data: the scaling run's 4 RL policies at 16,384 training episodes (file hashes checked against `scaling/out/frozen_policies.json`) and rule v2, replayed on the scaling run's 240 test campaigns (80 lines x 3 campaign seeds).
- Every per-plate error of rule v2 and the 4 policies matches the scaling run's results (`scaling/out/results/plates_stage*.csv`): 4,800 values, largest difference 5e-09 in mean squared error (those files keep 8 decimals).
- The swap runs were played again through the benchmark's own code (`scaling.common`): all 14 mixed assignments for all 4 policies on 6 campaigns of different lines (336 runs, `step4b_check_all_swaps.py`), and 4 assignments for policies 0 and 2 on 12 campaigns (96 runs, `step4_check.py`). Every per-plate error was identical.
- Intervals: the scaling run's own rule, as in `scaling/report.py` (4,000 draws resampling the 80 test lines, each with its 3 campaigns, and the 4 policies). It reproduces the scaling run's interval for the gap, 0.44 to 1.15.
- Not in the scaling run's frozen plan: designed after its results, on the same 80 test lines; the intervals are not adjusted for the many comparisons made here.
- Limits: 1 public screen (PRISM 19Q4, replayed: readings come from 3 replicate plates, nothing is measured anew), 1 budget (384 wells in 4 plates), 4 trained policies. The estimator was built together with rule v2, so it may favour rule v2. The swap runs are diagnostics, not a new planner.
