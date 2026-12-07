"""Step 10: intervals by the benchmark's own frozen rule (scaling/report.py): 4,000 draws that resample the 80
test lines (each keeps its 3 campaigns; numpy default_rng(0)) and, for every quantity that averages over the 4 RL
policies, also resample the policies (default_rng(1)); 95% intervals by inverted_cdf quantiles. Must reproduce the
published rule v2 minus RL interval at 16,384 episodes (0.78, 0.44 to 1.15) exactly.

Covers: the gap, every plate assignment, both hand-over orders, the last- and first-plate swaps and their contrast,
and, when out/replay_shapley.npz exists (step 9), each plate's Shapley share of the gap over all 16 assignments.
Writes out/step10_intervals.json.
"""
import itertools, json, math, os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DRAWS = 4000
SEEDS = (0, 1, 2, 3)


def load():
    z = np.load(os.path.join(HERE, "out", "replay.npz"))
    names, mse = [str(s) for s in z["seqs"]], z["mse"]
    p = os.path.join(HERE, "out", "replay_shapley.npz")
    y = np.load(p) if os.path.exists(p) else None
    if y is not None and len(y["line"]) == len(z["line"]):
        assert [str(a) for a in y["line"]] == [str(a) for a in z["line"]] and list(y["seed"]) == list(z["seed"])
        names += [str(s) for s in y["seqs"]]
        mse = np.concatenate([mse, y["mse"]], axis=1)
    return z, names, mse


z, names, mse = load()
lines = sorted({str(a) for a in z["line"]})
cseeds = sorted({int(a) for a in z["seed"]})
li = np.array([lines.index(str(a)) for a in z["line"]])
n = len(lines)


def per_line(x):                                   # (campaigns, ...) -> (lines, ...), summed over each line's campaigns
    out = np.zeros((n,) + x.shape[1:])
    np.add.at(out, li, x)
    return out


MP = per_line(z["mse_prior"])
rng = np.random.default_rng(0)
C = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(DRAWS)]).astype(float)
rng_s = np.random.default_rng(1)
SI = np.stack([rng_s.integers(0, len(SEEDS), len(SEEDS)) for _ in range(DRAWS)])


def seq_name(kind, s):
    return "-".join("v2" if c == "V" else f"rl{s}" for c in kind)


kinds = sorted({"".join("V" if x == "v2" else "R" for x in nm.split("-")) for nm in names})
S = {}                                             # kind -> (seeds, lines, plates) per-line summed mse
for k in kinds:
    S[k] = np.stack([per_line(mse[:, names.index(seq_name(k, s))]) for s in SEEDS])
E_pt = {k: S[k].sum(1) / MP.sum() for k in kinds}                       # (seeds, plates)
E_bt = {}
for k in kinds:
    A = np.stack([(C @ S[k][s]) / (C @ MP)[:, None] for s in range(len(SEEDS))])     # (seeds, draws, plates)
    E_bt[k] = A[SI.T, np.arange(DRAWS)].mean(axis=0) if "R" in k else A[0]           # (draws, plates)


def cut_pt(k, p=3):
    return 100 * (1 - E_pt[k][:, p].mean())


def q(x):
    lo, hi = np.quantile(x, [0.025, 0.975], method="inverted_cdf")
    return [round(float(lo), 6), round(float(hi), 6)]


def diff(x, y, p=3):
    """cut(x) - cut(y) in points: point, 95% interval, and per RL policy."""
    d_bt = 100 * (E_bt[y][:, p] - E_bt[x][:, p])
    per = [100 * (E_pt[y][s, p] - E_pt[x][s, p]) for s in range(len(SEEDS))]
    return dict(points=round(cut_pt(x, p) - cut_pt(y, p), 6), ci95=q(d_bt), per_policy=[round(float(v), 6) for v in per])


out = dict(method="report.py: 4,000 draws, lines resampled with default_rng(0), RL policies resampled with "
                  "default_rng(1), inverted_cdf quantiles", kinds=kinds)
out["error_cut_384"] = {k: round(cut_pt(k), 6) for k in kinds}
out["error_cut_by_plate"] = {k: [round(cut_pt(k, p), 6) for p in range(4)] for k in ("VVVV", "RRRR")}
out["gap_rule_v2_minus_rl"] = diff("VVVV", "RRRR")
out["gap_by_plate"] = [diff("VVVV", "RRRR", p) for p in range(4)]
out["vs_rule_v2"] = {k: diff(k, "VVVV") for k in kinds if k != "VVVV"}
out["handover_rl_takes_over"] = {f"{a} -> {b}": diff(b, a) for a, b in
                                 (("VVVV", "VVVR"), ("VVVR", "VVRR"), ("VVRR", "VRRR"), ("VRRR", "RRRR"))}
out["handover_rule_v2_takes_over"] = {f"{a} -> {b}": diff(b, a) for a, b in
                                      (("RRRR", "RRRV"), ("RRRV", "RRVV"), ("RRVV", "RVVV"), ("RVVV", "VVVV"))}
last = 100 * (E_bt["RRRR"][:, 3] - E_bt["RRRV"][:, 3])
first = 100 * (E_bt["RRRR"][:, 3] - E_bt["VRRR"][:, 3])
lp = diff("RRRV", "RRRR")
fp = diff("VRRR", "RRRR")
out["last_plate_swap_on_rl"] = lp
out["first_plate_swap_on_rl"] = fp
out["last_minus_first"] = dict(points=round(lp["points"] - fp["points"], 6), ci95=q(last - first),
                               per_policy=[round(a - b, 6) for a, b in zip(lp["per_policy"], fp["per_policy"])])
g = 100 * (E_bt["RRRR"][:, 3] - E_bt["VVVV"][:, 3])
out["last_plate_share_of_gap"] = dict(share=round(lp["points"] / out["gap_rule_v2_minus_rl"]["points"], 6),
                                      ci95=q(last / g))
inter = 100 * ((E_bt["RRRR"][:, 3] - E_bt["RRRV"][:, 3]) - (E_bt["VVVR"][:, 3] - E_bt["VVVV"][:, 3]))
out["last_plate_order_effect"] = dict(points=round(lp["points"] - diff("VVVV", "VVVR")["points"], 6), ci95=q(inter))

# Shapley share of each plate: average over all orders of the gain when rule v2 takes that plate over.
if len(kinds) == 16:
    def kind_of(Vset):
        return "".join("V" if p in Vset else "R" for p in range(4))

    def shap(cuts):                                   # cuts: kind -> value (scalar or array)
        phi = []
        for p in range(4):
            others = [x for x in range(4) if x != p]
            tot = 0.0
            for r in range(4):
                for Sset in itertools.combinations(others, r):
                    w = math.factorial(r) * math.factorial(3 - r) / math.factorial(4)
                    tot = tot + w * (cuts[kind_of(set(Sset) | {p})] - cuts[kind_of(set(Sset))])
            phi.append(tot)
        return phi

    pt = shap({k: cut_pt(k) for k in kinds})
    bt = shap({k: 100 * (1 - E_bt[k][:, 3]) for k in kinds})
    per = [shap({k: 100 * (1 - E_pt[k][s, 3]) for k in kinds}) for s in range(len(SEEDS))]
    out["shapley_by_plate"] = [dict(plate=p + 1, points=round(pt[p], 6), ci95=q(bt[p]),
                                    per_policy=[round(float(per[s][p]), 6) for s in range(len(SEEDS))],
                                    share_of_gap=round(pt[p] / out["gap_rule_v2_minus_rl"]["points"], 6))
                               for p in range(4)]
    out["shapley_plates_3_4"] = dict(points=round(pt[2] + pt[3], 6), ci95=q(bt[2] + bt[3]),
                                     per_policy=[round(float(per[s][2] + per[s][3]), 6) for s in range(len(SEEDS))])
    out["shapley_plates_1_2"] = dict(points=round(pt[0] + pt[1], 6), ci95=q(bt[0] + bt[1]),
                                     per_policy=[round(float(per[s][0] + per[s][1]), 6) for s in range(len(SEEDS))])
    assert abs(sum(pt) - out["gap_rule_v2_minus_rl"]["points"]) < 1e-5, (sum(pt), out["gap_rule_v2_minus_rl"])

pub = json.load(open(os.path.join(os.path.dirname(HERE), "scaling", "out", "results", "summary.json")))["paired_error_cut_384"]
pg = pub["rule_v2 - rl_16384"]
assert abs(100 * pg["diff"] - out["gap_rule_v2_minus_rl"]["points"]) < 1e-3
assert abs(100 * pg["lo"] - out["gap_rule_v2_minus_rl"]["ci95"][0]) < 1e-3, (pg, out["gap_rule_v2_minus_rl"])
assert abs(100 * pg["hi"] - out["gap_rule_v2_minus_rl"]["ci95"][1]) < 1e-3, (pg, out["gap_rule_v2_minus_rl"])
out["published_gap_interval_reproduced"] = [100 * pg["lo"], 100 * pg["hi"]]
with open(os.path.join(HERE, "out", "step10_intervals.json"), "w") as f:
    json.dump(out, f, indent=1)
g_ = out["gap_rule_v2_minus_rl"]
print("gap", round(g_["points"], 3), [round(x, 2) for x in g_["ci95"]], "per policy", [round(x, 2) for x in g_["per_policy"]])
for k in ("last_plate_swap_on_rl", "first_plate_swap_on_rl", "last_minus_first", "last_plate_share_of_gap",
          "last_plate_order_effect"):
    print(k, json.dumps(out[k]))
for k in ("handover_rl_takes_over", "handover_rule_v2_takes_over"):
    for a, b in out[k].items():
        print(k, a, round(b["points"], 3), [round(x, 2) for x in b["ci95"]])
if "shapley_by_plate" in out:
    for r in out["shapley_by_plate"]:
        print("shapley plate", r["plate"], round(r["points"], 3), [round(x, 2) for x in r["ci95"]], r["per_policy"])
