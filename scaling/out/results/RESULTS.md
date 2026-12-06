# Retest or explore: scaling RL, plate by plate

80 fresh test lines x 3 campaigns = 240 campaigns; 384 drugs, 4 plates of 96 wells; every planner plays the same campaigns, every reading (first test or repeat) takes one well, a repeat is a real independent replicate plate, and rule v2's estimator makes every prediction. Historical PRISM readings replayed; no experiment ran. Error cut = share of the prior's error removed (pooled over campaigns). Intervals: 95%, resampling test lines (and training seeds for RL means).

Prespecified error level (frozen before training, from fixed sampling on the training lines): E = 0.7306, an error cut of 26.9%.

## Error cut by plate

| Planner | 96 wells | 192 | 288 | 384 (95% interval) | Wells to reach the error level | Repeats per campaign |
|---|---|---|---|---|---|---|
| Fixed sampling (screen each drug once) | 17.3% | 22.2% | 25.6% | 28.2% (24.7 to 31.9) | 336 (228 to >384) | 0 |
| Standard repeat rule (2 SD) | 17.3% | 22.4% | 25.9% | 29.3% (25.7 to 32.8) | 317 (221 to >384) | 34 |
| Rule v2 planner (strongest scripted) | 22.5% | 26.2% | 29.6% | 31.3% (27.8 to 34.7) | 212 (125 to 336) | 156 |
| RL, 0 episodes (mean of 4 seeds) | 17.1% | 19.1% | 25.7% | 28.1% (24.5 to 31.8) | 338 (254 to >384) | 179 |
| RL, 64 episodes (mean of 4 seeds) | 13.6% | 17.2% | 22.9% | 25.7% (20.6 to 30.5) | >384 (270 to >384) | 158 |
| RL, 256 episodes (mean of 4 seeds) | 13.2% | 17.7% | 24.3% | 27.1% (23.3 to 31.1) | 377 (266 to >384) | 147 |
| RL, 1,024 episodes (mean of 4 seeds) | 18.6% | 21.5% | 26.7% | 29.1% (25.6 to 32.7) | 296 (218 to >384) | 163 |
| RL, 4,096 episodes (mean of 4 seeds) | 18.0% | 21.9% | 26.8% | 29.9% (26.4 to 33.5) | 292 (214 to >384) | 144 |
| RL, 16,384 episodes (mean of 4 seeds) | 19.6% | 24.6% | 28.3% | 30.5% (27.0 to 33.9) | 253 (167 to 379) | 141 |

Wells to reach the error level: linear between plate ends; '>384' = not reached within the budget (the interval's end shows how often that happens across resamples).

## RL training budget

| Episodes | Training CPU min (mean per seed) | Error cut at 384 wells, mean of seeds | Minus fixed sampling | Minus standard rule | Minus rule v2 planner | Seed 0 | Seed 1 | Seed 2 | Seed 3 |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.0 | 28.10% (24.46 to 31.78) | -0.13 (-1.36 to +1.06) | -1.15 (-2.31 to -0.04) | -3.17 (-4.36 to -2.06) | 28.51% | 29.49% | 26.66% | 27.76% |
| 64 | 0.6 | 25.73% (20.62 to 30.53) | -2.50 (-6.40 to +1.08) | -3.52 (-7.38 to -0.00) | -5.53 (-9.36 to -2.06) | 28.74% | 29.42% | 24.52% | 20.26% |
| 256 | 2.5 | 27.14% (23.30 to 31.07) | -1.09 (-2.88 to +1.12) | -2.11 (-3.87 to +0.03) | -4.13 (-5.94 to -2.00) | 27.06% | 30.27% | 25.93% | 25.32% |
| 1,024 | 9.8 | 29.06% (25.56 to 32.66) | +0.82 (-0.38 to +1.84) | -0.20 (-1.34 to +0.74) | -2.21 (-3.32 to -1.32) | 28.14% | 28.44% | 29.38% | 30.26% |
| 4,096 | 35.2 | 29.89% (26.42 to 33.48) | +1.65 (+0.83 to +2.37) | +0.64 (-0.05 to +1.23) | -1.38 (-1.96 to -0.87) | 30.12% | 29.86% | 29.16% | 30.41% |
| 16,384 | 125.2 | 30.49% (27.04 to 33.93) | +2.25 (+1.56 to +2.90) | +1.23 (+0.71 to +1.71) | -0.78 (-1.15 to -0.44) | 30.40% | 30.07% | 30.85% | 30.62% |

Differences are in error-cut points at 384 wells (RL minus the scripted planner).

Each RL budget against the next larger ones (error-cut points at 384 wells):

- 64 minus 0 episodes: -2.37 (-5.94 to +0.25)
- 256 minus 0 episodes: -0.96 (-2.27 to +0.34)
- 1,024 minus 0 episodes: +0.95 (-0.90 to +2.69)
- 4,096 minus 0 episodes: +1.79 (+0.70 to +2.80)
- 16,384 minus 0 episodes: +2.38 (+1.02 to +3.80)
- 256 minus 64 episodes: +1.41 (-1.00 to +3.98)
- 1,024 minus 64 episodes: +3.32 (-0.98 to +7.93)
- 4,096 minus 64 episodes: +4.15 (+0.78 to +8.28)
- 16,384 minus 64 episodes: +4.75 (+1.06 to +8.70)
- 1,024 minus 256 episodes: +1.91 (-0.65 to +4.41)
- 4,096 minus 256 episodes: +2.74 (+0.54 to +4.67)
- 16,384 minus 256 episodes: +3.34 (+0.96 to +5.32)
- 4,096 minus 1,024 episodes: +0.83 (-0.07 to +1.90)
- 16,384 minus 1,024 episodes: +1.43 (+0.66 to +2.40)
- 16,384 minus 4,096 episodes: +0.60 (+0.05 to +1.34)

## Decisions, by the rules frozen in the plan

- Winner at 384 wells: Rule v2 planner (strongest scripted), ahead of every other planner (all 95% intervals above 0).
- RL plateau: not reached; 16,384 episodes, the largest budget, is the first with no larger budget to beat it.

## Share of campaigns at or below the error level, by plate

| Planner | 96 wells | 192 | 288 | 384 |
|---|---|---|---|---|
| Fixed sampling (screen each drug once) | 22% | 25% | 33% | 41% |
| Standard repeat rule (2 SD) | 22% | 26% | 31% | 43% |
| Rule v2 planner (strongest scripted) | 27% | 37% | 47% | 50% |
| RL, 0 episodes (mean of 4 seeds) | 20% | 23% | 37% | 42% |
| RL, 64 episodes (mean of 4 seeds) | 16% | 21% | 32% | 37% |
| RL, 256 episodes (mean of 4 seeds) | 15% | 21% | 33% | 40% |
| RL, 1,024 episodes (mean of 4 seeds) | 22% | 27% | 40% | 46% |
| RL, 4,096 episodes (mean of 4 seeds) | 21% | 29% | 40% | 48% |
| RL, 16,384 episodes (mean of 4 seeds) | 22% | 33% | 43% | 49% |
