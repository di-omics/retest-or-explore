"""Summarise the frozen evaluation.

Primary: one frozen prediction function (rule v2's estimator) for every planner, on the 60 fresh lines, with
drug eligibility, noise and priors from the training-only pool. A learned budget's score is the mean over its
3 policy seeds; each seed is also listed. Differences are paired: same campaigns (line x campaign seed) and,
for low versus high budget, the same policy seed. 95% intervals resample the lines (4000 draws, each line
keeping its 3 campaigns). End-to-end scores (each rule's own predictions, as in v0) are reported separately.

Score = v0's: 1 - MSE(predictions, plate C) / MSE(prior, plate C), pooled over campaigns.

Usage: python -m rl.report [--out rl/out]   (writes OUT/results/RESULTS.md and summary.json, prints RESULTS.md)
"""
import argparse, csv, glob, json, os

import numpy as np

from rl.common import load_json

FRESH = "new_eval_untouched"
V0 = "v0_eval_previously_inspected"
PLANNER_LABEL = {"never_retest": "Never retest", "fixed": "Fixed baseline (retest every surprise)",
                 "v2": "Rule v2 planner"}
E2E_LABEL = {"never_retest": "Never retest (v0 shrinkage estimator)", "fixed": "Fixed baseline (v0 shrinkage estimator)",
             "reference": "Reference rule (its mechanism-pooled estimator)", "v2": "Rule v2 (its own estimator)"}
V0_PUBLISHED = {"never_retest": 0.150, "fixed": 0.154, "v2": 0.216}


def pid(r):
    if r["comparison"] == "end_to_end":
        return f"e2e|{r['planner']}"
    if r["planner"] == "learned":
        return f"learned|{r['policy_seed']}|{int(r['train_episodes'])}|{r['mode']}"
    return r["planner"]


class Block:
    """One evaluation set under one reference pool: (lines x campaign seeds) matrices per policy."""

    def __init__(self, rows, set_name, pool):
        rows = [r for r in rows if r["set"] == set_name and r["pool"] == pool]
        self.lines = sorted({r["line"] for r in rows})
        self.seeds = sorted({int(r["campaign_seed"]) for r in rows})
        li, si = {l: i for i, l in enumerate(self.lines)}, {s: j for j, s in enumerate(self.seeds)}
        shape = (len(self.lines), len(self.seeds))
        self.mse, self.rep, self.mp = {}, {}, np.full(shape, np.nan)
        for r in rows:
            p, i, j = pid(r), li[r["line"]], si[int(r["campaign_seed"])]
            self.mse.setdefault(p, np.full(shape, np.nan))[i, j] = float(r["mse"])
            self.rep.setdefault(p, np.full(shape, np.nan))[i, j] = float(r["drugs_repeated"])
            self.mp[i, j] = float(r["mse_prior"])
        assert all(np.isfinite(m).all() for m in self.mse.values()), "unpaired campaigns"
        if "v2" in self.mse:   # rule v2's own estimator is the shared one: same plays, same numbers
            self.mse["e2e|v2"], self.rep["e2e|v2"] = self.mse["v2"], self.rep["v2"]

    def members(self, key):
        if isinstance(key, tuple):
            mode, ep = key
            return sorted((p for p in self.mse if p.startswith("learned|") and p.endswith(f"|{ep}|{mode}")),
                          key=lambda p: int(p.split("|")[1]))
        return [key]

    def one(self, p, idx=slice(None)):
        return 1 - self.mse[p][idx].sum() / self.mp[idx].sum()

    def score(self, key, idx=slice(None)):
        return float(np.mean([self.one(p, idx) for p in self.members(key)]))

    def per_seed(self, key):
        return [self.one(p) for p in self.members(key)]

    def repeats(self, key):
        return float(np.mean([self.rep[p].mean() for p in self.members(key)]))

    def diff(self, a, b, boots):
        pa, pb = self.members(a), self.members(b)
        pairs = list(zip(pa, pb)) if len(pa) == len(pb) else [(x, y) for x in pa for y in pb]
        stat = lambda idx: np.mean([self.one(x, idx) - self.one(y, idx) for x, y in pairs])
        bd = np.array([stat(i) for i in boots])
        seeds = [self.one(x) - self.one(y) for x, y in pairs] if len(pairs) > 1 else []
        wins = float(np.mean([(self.mse[x] < self.mse[y]).mean() for x, y in pairs]))
        return dict(diff=float(stat(slice(None))), lo=float(np.quantile(bd, 0.025)), hi=float(np.quantile(bd, 0.975)),
                    per_seed=seeds, wins=wins)


def fmt_seeds(v):
    return " / ".join(f"{x:+.3f}" if x < 0 else f"{x:.3f}" for x in v)


def primary(L, S, b, title, eps, low, high):
    rng = np.random.default_rng(0)
    boots = [rng.integers(0, len(b.lines), len(b.lines)) for _ in range(4000)]
    L.append(f"\n## {title}\n")
    L.append(f"{len(b.lines)} lines x {len(b.seeds)} campaign seeds = {b.mp.size} paired campaigns per planner. "
             f"Every row uses the same frozen prediction function (rule v2's estimator); only the wells differ.\n")
    L.append("| Planner | Score | Policy seeds 0 / 1 / 2 | Drugs repeated per campaign |")
    L.append("|---|---|---|---|")
    L.append("| Prior only (no wells) | 0 | | 0 |")
    rows = {}
    for p in ("never_retest", "fixed", "v2"):
        rows[p] = b.score(p)
        L.append(f"| {PLANNER_LABEL[p]} | {b.score(p):.3f} | | {b.repeats(p):.0f} |")
    for mode in ("deterministic", "sampled"):
        for ep in eps:
            k = (mode, ep)
            tag = " (low)" if ep == low else " (high)" if ep == high else ""
            label = f"Learned, {ep} episodes{tag}" + (", sampled" if mode == "sampled" else "")
            rows[f"learned_{ep}_{mode}"] = dict(mean=b.score(k), per_seed=b.per_seed(k), repeats=b.repeats(k))
            L.append(f"| {label} | {b.score(k):.3f} | {fmt_seeds(b.per_seed(k))} | {b.repeats(k):.0f} |")
    L.append("\nPaired differences (first minus second):\n")
    L.append("| Comparison | Difference | 95% interval over lines | Policy seeds 0 / 1 / 2 | Campaigns won |")
    L.append("|---|---|---|---|---|")
    comps = [(("deterministic", high), ("deterministic", low), "Learned high minus learned low"),
             (("sampled", high), ("sampled", low), "Learned high minus learned low, sampled"),
             (("deterministic", high), "v2", "Learned high minus rule v2 planner"),
             (("deterministic", low), "v2", "Learned low minus rule v2 planner"),
             (("deterministic", high), "fixed", "Learned high minus fixed baseline"),
             (("deterministic", low), "fixed", "Learned low minus fixed baseline"),
             ("v2", "fixed", "Rule v2 planner minus fixed baseline"),
             ("fixed", "never_retest", "Fixed baseline minus never retest")]
    out = {}
    for x, y, label in comps:
        d = b.diff(x, y, boots)
        out[label] = d
        L.append(f"| {label} | {d['diff']:+.3f} | {d['lo']:+.3f} to {d['hi']:+.3f} | "
                 f"{' / '.join(f'{v:+.3f}' for v in d['per_seed'])} | {d['wins']:.0%} |")
    S[title] = dict(lines=len(b.lines), campaign_seeds=b.seeds, scores=rows, differences=out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="rl/out")
    a = ap.parse_args()
    rows = list(csv.DictReader(open(os.path.join(a.out, "results", "eval_campaigns.csv"))))
    metas = [load_json(p) for p in sorted(glob.glob(os.path.join(a.out, "runs", "seed*", "meta.json")))]
    logs = {os.path.basename(os.path.dirname(p)): list(csv.DictReader(open(p)))
            for p in sorted(glob.glob(os.path.join(a.out, "runs", "seed*", "train_log.csv")))}
    frozen = load_json(os.path.join(a.out, "frozen_policies.json"))
    low, high = frozen["low_episodes"], frozen["high_episodes"]
    eps = sorted({int(e) for m in metas for e in m["saved"]})
    fresh, v0 = Block(rows, FRESH, "training_only"), Block(rows, V0, "training_only")
    v0full = Block(rows, V0, "v0_full")
    L, S = ["# RL compute pilot: results\n"], {}
    L.append("Simulated campaigns that replay historical PRISM 19Q4 plate readings; no new experiments were run. "
             f"Low budget = {low} training episodes, high = {high} (one episode = one simulated campaign of 384 "
             "wells). Drug eligibility, plate noise and priors come from the 295 training lines only.\n")
    primary(L, S, fresh, "Primary: fresh lines (60 untouched lines), one frozen prediction function", eps, low, high)
    primary(L, S, v0, "Same comparison on v0's 20 lines (previously inspected)", eps, low, high)
    # end-to-end, separately
    L.append("\n## End-to-end scores, labelled separately (each rule's own predictions, as v0 scored them)\n")
    L.append("Same campaigns and training-only pool. Not a comparison of planners: estimators differ by row.\n")
    L.append("| Rule | Fresh lines | v0's lines (previously inspected) |")
    L.append("|---|---|---|")
    e2e = {}
    for p in ("never_retest", "fixed", "reference", "v2"):
        e2e[p] = dict(fresh=fresh.score(f"e2e|{p}"), v0_lines=v0.score(f"e2e|{p}"))
        L.append(f"| {E2E_LABEL[p]} | {e2e[p]['fresh']:.3f} | {e2e[p]['v0_lines']:.3f} |")
    chk = {p: v0full.score(f"e2e|{p}") for p in V0_PUBLISHED}
    L.append(f"\nHarness check with v0's own full pool on v0's 20 lines (seeds 11 to 13): " + ", ".join(
        f"{E2E_LABEL[p].split(' (')[0].lower()} {chk[p]:.3f} (v0 published {V0_PUBLISHED[p]:.3f})" for p in chk) + ".\n")
    S["end_to_end"] = dict(training_only_pool=e2e, v0_full_pool_check=chk, v0_published=V0_PUBLISHED)
    # training effort
    L.append("\n## Training effort (per policy seed; 3 seeds ran in parallel, 1 CPU thread each)\n")
    L.append("| Checkpoint | Gradient updates | Simulated training campaigns | Wells replayed | CPU minutes, mean (range) |")
    L.append("|---|---|---|---|---|")
    eff = {}
    for ep in eps:
        sv = [m["saved"][str(ep)] for m in metas]
        cpu = np.array([x["train_cpu_seconds"] for x in sv]) / 60
        eff[ep] = dict(updates=sv[0]["updates"], episodes=ep, wells=sv[0]["wells_replayed"],
                       cpu_minutes=[round(float(c), 2) for c in cpu])
        L.append(f"| {ep} episodes | {sv[0]['updates']} | {ep} | {sv[0]['wells_replayed']:,} | "
                 f"{cpu.mean():.1f} ({cpu.min():.1f} to {cpu.max():.1f}) |")
    m0 = metas[0]
    L.append(f"\nPolicy: {m0['n_params']} parameters. Each update: {m0['batch']} campaigns x {m0['rollouts']} "
             f"rollouts, Adam, learning rate {m0['lr']}. Training lines: {m0['train_lines_eligible']}. CPU times "
             f"include one monitoring play of the fixed baseline per training campaign (1 estimator call per "
             f"{m0['rollouts']} episodes), never used for gradients. Machine: {m0['machine']['platform']}, "
             f"{m0['machine']['cpus']} CPUs.\n")
    S["training_effort"] = eff
    L.append("## Training curve (training lines only)\n")
    L.append("Sampled policy minus the fixed baseline's wells, both through the shared estimator, on the same "
             "training campaigns:\n")
    L.append("| Episodes | " + " | ".join(f"policy seed {k[4:]}" for k in logs) + " | Mean |")
    L.append("|---|" + "---|" * (len(logs) + 1))
    edges, curve = [0] + [e for e in eps if e > 0], []
    for a0, b0 in zip(edges[:-1], edges[1:]):
        vals = [float(np.mean([float(r["mean_reward_minus_reference"]) for r in rs if a0 < int(r["episodes"]) <= b0]))
                for rs in logs.values()]
        curve.append(dict(episodes=[a0 + 1, b0], per_seed=vals))
        L.append(f"| {a0 + 1} to {b0} | " + " | ".join(f"{v:+.3f}" for v in vals) + f" | {np.mean(vals):+.3f} |")
    S["training_curve"] = curve
    text = "\n".join(L) + "\n"
    with open(os.path.join(a.out, "results", "RESULTS.md"), "w") as f:
        f.write(text)
    with open(os.path.join(a.out, "results", "summary.json"), "w") as f:
        json.dump(S, f, indent=1)
    print(text)


if __name__ == "__main__":
    main()
