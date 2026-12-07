"""Step 1 (saved results only, nothing rerun): where RL at 16,384 episodes loses to rule v2's planner.
Reads scaling/out/results/plates_stage{1,2}.csv. Pooled error cut, as the benchmark scores it:
1 - sum(mse) / sum(mse_prior) over campaigns. RL = mean of its 4 seeds' mse per campaign."""
import csv, json, os, sys
from collections import defaultdict
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(os.path.dirname(HERE), "scaling", "out", "results")
rows = list(csv.DictReader(open(f"{R}/plates_stage1.csv"))) + list(csv.DictReader(open(f"{R}/plates_stage2.csv")))
key = lambda r: (r["line"], int(r["campaign_seed"]))
v2, rl, once, std = defaultdict(dict), defaultdict(lambda: defaultdict(list)), defaultdict(dict), defaultdict(dict)
meta = {}
for r in rows:
    k, p = key(r), int(r["plate"])
    meta[k] = (r["line_name"], float(r["mse_prior"]))
    if r["planner"] == "rule_v2":
        v2[k][p] = (float(r["mse"]), int(r["drugs_tested"]), int(r["drugs_repeated"]))
    elif r["planner"] == "screen_once":
        once[k][p] = float(r["mse"])
    elif r["planner"] == "standard_rule":
        std[k][p] = float(r["mse"])
    elif r["planner"] == "rl" and r["train_episodes"] == "16384":
        rl[k][p].append((float(r["mse"]), int(r["drugs_tested"]), int(r["drugs_repeated"])))
camps = sorted(v2)
assert len(camps) == 240 and all(len(rl[k][p]) == 4 for k in camps for p in range(1, 5))
prior = np.array([meta[k][1] for k in camps]); S = prior.sum()
out = {"campaigns": len(camps), "lines": len({k[0] for k in camps})}

# 1. by plate
byplate = []
for p in range(1, 5):
    m2 = np.array([v2[k][p][0] for k in camps]); mr = np.array([np.mean([x[0] for x in rl[k][p]]) for k in camps])
    rep2 = np.mean([v2[k][p][2] for k in camps]); repr_ = np.mean([np.mean([x[2] for x in rl[k][p]]) for k in camps])
    byplate.append(dict(plate=p, wells=96 * p, cut_v2=1 - m2.sum() / S, cut_rl=1 - mr.sum() / S,
                        gap_points=100 * (mr.sum() - m2.sum()) / S, repeats_v2=rep2, repeats_rl=repr_))
out["by_plate"] = byplate

# 2. per campaign at 384 wells: contribution to the pooled gap (points of error cut)
contrib = np.array([100 * (np.mean([x[0] for x in rl[k][4]]) - v2[k][4][0]) / S for k in camps])
out["gap_384_points"] = float(contrib.sum())
o = np.argsort(-contrib)
out["campaigns_rl_worse"] = int((contrib > 0).sum())
out["share_of_gap_from_worst_10pct_campaigns"] = float(contrib[o[:24]].sum() / contrib.sum())
out["share_of_gap_from_worst_25pct_campaigns"] = float(contrib[o[:60]].sum() / contrib.sum())
# per line (3 campaigns each)
line_c = defaultdict(float)
for k, c in zip(camps, contrib):
    line_c[k[0]] += c
lc = sorted(line_c.items(), key=lambda t: -t[1])
out["lines_rl_worse"] = sum(c > 0 for _, c in lc)
out["share_of_gap_from_worst_8_lines"] = float(sum(c for _, c in lc[:8]) / contrib.sum())
names = {k[0]: meta[k][0] for k in camps}
out["worst_lines"] = [(l, names[l], round(c, 3)) for l, c in lc[:8]]
out["best_lines"] = [(l, names[l], round(c, 3)) for l, c in lc[-5:]]
# per plate contributions, same idea, to see whether the same campaigns carry the early gap
for p in (1, 4):
    cp = np.array([100 * (np.mean([x[0] for x in rl[k][p]]) - v2[k][p][0]) / S for k in camps])
    out[f"plate{p}_campaigns_rl_worse"] = int((cp > 0).sum())
c1 = np.array([100 * (np.mean([x[0] for x in rl[k][1]]) - v2[k][1][0]) / S for k in camps])
out["corr_campaign_gap_plate1_vs_384"] = float(np.corrcoef(c1, contrib)[0, 1])
# 3. seeds: does each seed lose on the same campaigns?
seed_c = np.array([[100 * (rl[k][4][s][0] - v2[k][4][0]) / S for k in camps] for s in range(4)])
out["gap_384_by_seed"] = [float(x) for x in seed_c.sum(1)]
cc = np.corrcoef(seed_c); out["mean_corr_between_seeds"] = float(cc[np.triu_indices(4, 1)].mean())
# 4. tissue
tis = defaultdict(list)
for k, c in zip(camps, contrib):
    tis[meta[k][0].split("_", 1)[1]].append(c)
out["by_tissue"] = sorted([(t, len(v) // 3, round(sum(v), 3)) for t, v in tis.items()], key=lambda t: -t[2])
# 5. line difficulty: does the gap grow with how far the line sits from its priors (mse_prior)?
q = np.quantile(prior, [1/3, 2/3])
grp = np.digitize(prior, q)
out["gap_by_prior_error_tercile"] = [dict(tercile=g, campaigns=int((grp == g).sum()),
    gap_points=float(contrib[grp == g].sum()),
    cut_v2=float(1 - sum(v2[k][4][0] for k, gg in zip(camps, grp) if gg == g) / prior[grp == g].sum()),
    cut_rl=float(1 - sum(np.mean([x[0] for x in rl[k][4]]) for k, gg in zip(camps, grp) if gg == g) / prior[grp == g].sum()))
    for g in range(3)]
conv = lambda o: o.item() if hasattr(o, "item") else str(o)
json.dump(out, open(os.path.join(HERE, "out", "step1_plates.json"), "w"), indent=1, default=conv)
print(json.dumps(out, indent=1, default=conv))
