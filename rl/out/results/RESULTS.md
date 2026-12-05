# RL compute pilot: results

Simulated campaigns that replay historical PRISM 19Q4 plate readings; no new experiments were run. Low budget = 256 training episodes, high = 4096 (one episode = one simulated campaign of 384 wells). Drug eligibility, plate noise and priors come from the 295 training lines only.


## Primary: fresh lines (60 untouched lines), one frozen prediction function

60 lines x 3 campaign seeds = 180 paired campaigns per planner. Every row uses the same frozen prediction function (rule v2's estimator); only the wells differ.

| Planner | Score | Policy seeds 0 / 1 / 2 | Drugs repeated per campaign |
|---|---|---|---|
| Prior only (no wells) | 0 | | 0 |
| Never retest | 0.285 | | 0 |
| Fixed baseline (retest every surprise) | 0.298 | | 36 |
| Rule v2 planner | 0.316 | | 154 |
| Learned, 0 episodes | 0.279 | 0.276 / 0.297 / 0.265 | 175 |
| Learned, 256 episodes (low) | 0.236 | 0.179 / 0.255 / 0.275 | 149 |
| Learned, 1024 episodes | 0.305 | 0.302 / 0.306 / 0.306 | 162 |
| Learned, 4096 episodes (high) | 0.305 | 0.311 / 0.298 / 0.306 | 141 |
| Learned, 0 episodes, sampled | 0.275 | 0.274 / 0.274 / 0.276 | 112 |
| Learned, 256 episodes (low), sampled | 0.276 | 0.278 / 0.276 / 0.275 | 112 |
| Learned, 1024 episodes, sampled | 0.289 | 0.298 / 0.283 / 0.287 | 125 |
| Learned, 4096 episodes (high), sampled | 0.307 | 0.311 / 0.300 / 0.310 | 129 |

Paired differences (first minus second):

| Comparison | Difference | 95% interval over lines | Policy seeds 0 / 1 / 2 | Campaigns won |
|---|---|---|---|---|
| Learned high minus learned low | +0.069 | +0.057 to +0.080 | +0.132 / +0.042 / +0.032 | 87% |
| Learned high minus learned low, sampled | +0.031 | +0.026 to +0.035 | +0.033 / +0.024 / +0.035 | 84% |
| Learned high minus rule v2 planner | -0.011 | -0.014 to -0.008 | -0.005 / -0.018 / -0.010 | 33% |
| Learned low minus rule v2 planner | -0.080 | -0.092 to -0.067 | -0.137 / -0.060 / -0.041 | 11% |
| Learned high minus fixed baseline | +0.007 | +0.003 to +0.011 | +0.013 / +0.000 / +0.009 | 61% |
| Learned low minus fixed baseline | -0.061 | -0.073 to -0.050 | -0.119 / -0.042 / -0.023 | 20% |
| Rule v2 planner minus fixed baseline | +0.018 | +0.013 to +0.023 |  | 76% |
| Fixed baseline minus never retest | +0.013 | +0.008 to +0.018 |  | 71% |

## Same comparison on v0's 20 lines (previously inspected)

20 lines x 3 campaign seeds = 60 paired campaigns per planner. Every row uses the same frozen prediction function (rule v2's estimator); only the wells differ.

| Planner | Score | Policy seeds 0 / 1 / 2 | Drugs repeated per campaign |
|---|---|---|---|
| Prior only (no wells) | 0 | | 0 |
| Never retest | 0.189 | | 0 |
| Fixed baseline (retest every surprise) | 0.201 | | 28 |
| Rule v2 planner | 0.223 | | 161 |
| Learned, 0 episodes | 0.189 | 0.187 / 0.204 / 0.175 | 176 |
| Learned, 256 episodes (low) | 0.158 | 0.130 / 0.172 / 0.172 | 150 |
| Learned, 1024 episodes | 0.212 | 0.210 / 0.213 / 0.213 | 162 |
| Learned, 4096 episodes (high) | 0.208 | 0.218 / 0.192 / 0.216 | 142 |
| Learned, 0 episodes, sampled | 0.183 | 0.179 / 0.189 / 0.180 | 111 |
| Learned, 256 episodes (low), sampled | 0.181 | 0.181 / 0.179 / 0.183 | 112 |
| Learned, 1024 episodes, sampled | 0.196 | 0.206 / 0.192 / 0.190 | 125 |
| Learned, 4096 episodes (high), sampled | 0.209 | 0.215 / 0.198 / 0.213 | 128 |

Paired differences (first minus second):

| Comparison | Difference | 95% interval over lines | Policy seeds 0 / 1 / 2 | Campaigns won |
|---|---|---|---|---|
| Learned high minus learned low | +0.050 | +0.035 to +0.069 | +0.088 / +0.020 / +0.044 | 77% |
| Learned high minus learned low, sampled | +0.028 | +0.018 to +0.038 | +0.034 / +0.019 / +0.030 | 74% |
| Learned high minus rule v2 planner | -0.015 | -0.022 to -0.008 | -0.005 / -0.031 / -0.008 | 33% |
| Learned low minus rule v2 planner | -0.065 | -0.087 to -0.046 | -0.093 / -0.051 / -0.052 | 16% |
| Learned high minus fixed baseline | +0.007 | -0.001 to +0.017 | +0.017 / -0.009 / +0.014 | 61% |
| Learned low minus fixed baseline | -0.043 | -0.061 to -0.028 | -0.071 / -0.029 / -0.030 | 29% |
| Rule v2 planner minus fixed baseline | +0.022 | +0.011 to +0.034 |  | 78% |
| Fixed baseline minus never retest | +0.012 | +0.002 to +0.022 |  | 70% |

## End-to-end scores, labelled separately (each rule's own predictions, as v0 scored them)

Same campaigns and training-only pool. Not a comparison of planners: estimators differ by row.

| Rule | Fresh lines | v0's lines (previously inspected) |
|---|---|---|
| Never retest (v0 shrinkage estimator) | 0.227 | 0.156 |
| Fixed baseline (v0 shrinkage estimator) | 0.221 | 0.162 |
| Reference rule (its mechanism-pooled estimator) | 0.286 | 0.202 |
| Rule v2 (its own estimator) | 0.316 | 0.223 |

Harness check with v0's own full pool on v0's 20 lines (seeds 11 to 13): never retest 0.150 (v0 published 0.150), fixed baseline 0.154 (v0 published 0.154), rule v2 0.216 (v0 published 0.216).


## Training effort (per policy seed; 3 seeds ran in parallel, 1 CPU thread each)

| Checkpoint | Gradient updates | Simulated training campaigns | Wells replayed | CPU minutes, mean (range) |
|---|---|---|---|---|
| 0 episodes | 0 | 0 | 0 | 0.0 (0.0 to 0.0) |
| 256 episodes | 8 | 256 | 98,304 | 1.9 (1.9 to 1.9) |
| 1024 episodes | 32 | 1024 | 393,216 | 7.7 (7.6 to 7.8) |
| 4096 episodes | 128 | 4096 | 1,572,864 | 30.3 (29.8 to 31.1) |

Policy: 256 parameters. Each update: 8 campaigns x 4 rollouts, Adam, learning rate 0.02. Training lines: 295. CPU times include one monitoring play of the fixed baseline per training campaign (1 estimator call per 4 episodes), never used for gradients. Machine: macOS-27.2.1-arm64-arm-64bit, 10 CPUs.

## Training curve (training lines only)

Sampled policy minus the fixed baseline's wells, both through the shared estimator, on the same training campaigns:

| Episodes | policy seed 0 | policy seed 1 | policy seed 2 | Mean |
|---|---|---|---|---|
| 1 to 256 | -0.017 | -0.024 | -0.017 | -0.019 |
| 257 to 1024 | -0.008 | -0.017 | -0.017 | -0.014 |
| 1025 to 4096 | +0.010 | +0.007 | +0.010 | +0.009 |
