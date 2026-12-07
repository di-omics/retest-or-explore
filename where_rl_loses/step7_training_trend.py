"""Step 7: how RL's use of each plate changed with training, from the published per-plate results alone
(plates_stage1.csv and plates_stage2.csv: drugs tested and repeated after every plate, for every checkpoint).
Writes out/step7_training_trend.json."""
import csv, json, os
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
rows = []
for stage in (1, 2):
    with open(os.path.join(os.path.dirname(HERE), f"scaling/out/results/plates_stage{stage}.csv")) as f:
        rows += [dict(r, stage=stage) for r in csv.DictReader(f)]
acc = defaultdict(lambda: defaultdict(list))      # (planner, episodes) -> plate -> [(repeated, mse, mse_prior, seed)]
for r in rows:
    key = (r["planner"], r["train_episodes"])
    acc[key][int(r["plate"])].append((int(r["drugs_repeated"]), float(r["mse"]), float(r["mse_prior"]),
                                      r["policy_seed"], r["line"], r["campaign_seed"]))
out = {}
for key in sorted(acc, key=lambda k: (k[0] != "rl", int(k[1]) if k[1] else -1)):
    by = acc[key]
    rep = [np.mean([x[0] for x in by[p]]) for p in (1, 2, 3, 4)]
    per_plate = [rep[0]] + [rep[i] - rep[i - 1] for i in (1, 2, 3)]
    m4 = by[4]
    seeds = sorted({x[3] for x in m4})
    cut = 100 * (1 - sum(x[1] for x in m4) / sum(x[2] for x in m4))
    name = key[0] if not key[1] else f"rl {key[1]} episodes"
    by_seed = {}
    for sd in seeds:
        r_s = [np.mean([x[0] for x in by[p] if x[3] == sd]) for p in (1, 2, 3, 4)]
        by_seed[sd or "-"] = [round(float(r_s[0]), 6)] + [round(float(r_s[i] - r_s[i - 1]), 6) for i in (1, 2, 3)]
    out[name] = dict(repeats_on_plate_by_seed=by_seed, repeats_on_plate=[round(float(x), 6) for x in per_plate],
                     first_tests_on_plate=[round(96 - x, 6) for x in per_plate],
                     error_cut_384=round(cut, 6), seeds=len(seeds), campaigns=len(m4) // max(len(seeds), 1))
json.dump(out, open(os.path.join(HERE, "out", "step7_training_trend.json"), "w"), indent=1)
for k, v in out.items():
    print(f"{k:24s} repeats/plate {v['repeats_on_plate']}  first tests plate 4 {v['first_tests_on_plate'][3]:5.1f}  cut {v['error_cut_384']:.2f}  seeds {v['seeds']}")
