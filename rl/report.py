"""Summarise the frozen evaluation: pooled scores, paired differences with a bootstrap over lines, the
training curve, and the actual training effort.

Score = v0's: 1 - MSE(predictions, plate C) / MSE(prior, plate C), pooled over campaigns. A learned budget's
score is the mean over its 3 training seeds. Differences are paired: same campaigns (line x seed) and, for
low versus high budget, the same training seed. 95% intervals resample lines (4000 draws).

Usage: python -m rl.report [--out rl/out]   (writes OUT/results/RESULTS.md and prints it)
"""
import argparse, csv, glob, json, os

import numpy as np

from rl.common import load_json

SETS = [("new_eval_untouched", "60 untouched lines (no rule had been scored on them)"),
        ("v0_eval_previously_inspected", "v0's 20 evaluation lines (previously inspected: v0 scores were seen)")]
FIXED = [("never_retest", "Never retest (v0, as published)", "screen once", "v0 shrinkage"),
         ("baseline", "Fixed baseline (v0, as published)", "retest every surprise", "v0 shrinkage"),
         ("never_retest_wells+v2_est", "Never retest, v2 estimator", "screen once", "rule v2"),
         ("baseline_wells+v2_est", "Fixed baseline, v2 estimator", "retest every surprise", "rule v2"),
         ("rule_v2", "Rule v2 (strongest v0 rule)", "rule v2", "rule v2")]


def load(out):
    rows = list(csv.DictReader(open(os.path.join(out, "results", "eval_campaigns.csv"))))
    metas = [load_json(p) for p in sorted(glob.glob(os.path.join(out, "runs", "seed*", "meta.json")))]
    logs = {}
    for p in sorted(glob.glob(os.path.join(out, "runs", "seed*", "train_log.csv"))):
        logs[os.path.basename(os.path.dirname(p))] = list(csv.DictReader(open(p)))
    return rows, metas, logs, load_json(os.path.join(out, "frozen_policies.json"))


class Set:
    def __init__(self, rows, name):
        rows = [r for r in rows if r["set"] == name]
        self.lines = sorted({r["line"] for r in rows})
        self.seeds = sorted({int(r["seed"]) for r in rows})
        li, si = {l: i for i, l in enumerate(self.lines)}, {s: j for j, s in enumerate(self.seeds)}
        shape = (len(self.lines), len(self.seeds))
        self.mse, self.rep, self.mp = {}, {}, np.full(shape, np.nan)
        for r in rows:
            p, i, j = r["policy"], li[r["line"]], si[int(r["seed"])]
            self.mse.setdefault(p, np.full(shape, np.nan))[i, j] = float(r["mse"])
            self.rep.setdefault(p, np.full(shape, np.nan))[i, j] = float(r["drugs_repeated"])
            self.mp[i, j] = float(r["mse_prior"])
        assert all(np.isfinite(m).all() for m in self.mse.values())

    def group(self, key):
        """Policies behind a row: one fixed rule, or one learned budget over its training seeds."""
        if key in self.mse:
            return [key]
        mode, ep = key
        suffix = "_sampled" if mode == "sampled" else ""
        return sorted(p for p in self.mse if p.startswith("learned_s") and p.endswith(f"_ep{ep:05d}{suffix}"))

    def score(self, key, idx=slice(None)):
        return float(np.mean([1 - self.mse[p][idx].sum() / self.mp[idx].sum() for p in self.group(key)]))

    def diff(self, a, b, boots):
        d = self.score(a) - self.score(b)
        bd = [self.score(a, i) - self.score(b, i) for i in boots]
        pa, pb = self.group(a), self.group(b)
        if len(pa) == len(pb) > 1:     # learned versus learned: pair by training seed
            wins = np.mean([(self.mse[x] < self.mse[y]).mean() for x, y in zip(pa, pb)])
        else:
            wins = np.mean([(self.mse[x] < self.mse[y]).mean() for x in pa for y in pb])
        return d, np.quantile(bd, 0.025), np.quantile(bd, 0.975), wins

    def repeats(self, key):
        return float(np.mean([self.rep[p].mean() for p in self.group(key)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="rl/out")
    a = ap.parse_args()
    rows, metas, logs, frozen = load(a.out)
    low, high = frozen["low_episodes"], frozen["high_episodes"]
    eps = sorted({int(e) for m in metas for e in m["saved"]})
    L = []
    L.append("# RL compute pilot: results\n")
    L.append("Simulated campaigns that replay historical PRISM plate readings. No new experiments were run.\n")
    L.append(f"Low budget = {low} training episodes, high budget = {high} (one episode = one simulated campaign "
             f"of 384 wells). Learned rows are the mean of 3 training seeds; the learned policy picks wells and "
             f"rule v2's estimator makes its predictions.\n")
    for set_name, title in SETS:
        s = Set(rows, set_name)
        rng = np.random.default_rng(0)
        boots = [rng.integers(0, len(s.lines), len(s.lines)) for _ in range(4000)]
        L.append(f"\n## {title}\n")
        L.append(f"{len(s.lines)} lines x {len(s.seeds)} campaign seeds = {len(s.lines) * len(s.seeds)} campaigns per policy.\n")
        L.append("| Policy | Wells | Estimator | Score | Drugs repeated |")
        L.append("|---|---|---|---|---|")
        L.append("| Prior only | none | prior | 0 | 0 |")
        for key, label, wells, est in FIXED:
            L.append(f"| {label} | {wells} | {est} | {s.score(key):.3f} | {s.repeats(key):.0f} |")
        for ep in eps:
            tag = " (low)" if ep == low else " (high)" if ep == high else ""
            L.append(f"| Learned, {ep} episodes{tag} | learned | rule v2 | {s.score(('greedy', ep)):.3f} | "
                     f"{s.repeats(('greedy', ep)):.0f} |")
        L.append("\nSame checkpoints, sampling wells as in training (fixed random stream per campaign):\n")
        L.append("| Learned, sampled | " + " | ".join(f"{ep} episodes" for ep in eps) + " |")
        L.append("|---|" + "---|" * len(eps))
        L.append("| Score | " + " | ".join(f"{s.score(('sampled', ep)):.3f}" for ep in eps) + " |")
        L.append("| Drugs repeated | " + " | ".join(f"{s.repeats(('sampled', ep)):.0f}" for ep in eps) + " |")
        L.append("\nPaired differences (95% interval over lines; wins = share of campaigns where the first is better):\n")
        L.append("| Comparison | Difference | 95% interval | Wins |")
        L.append("|---|---|---|---|")
        comps = [(("greedy", high), ("greedy", low), "Learned high minus low budget"),
                 (("sampled", high), ("sampled", low), "Learned high minus low, sampled"),
                 (("greedy", high), "rule_v2", "Learned high minus rule v2"),
                 (("greedy", low), "rule_v2", "Learned low minus rule v2"),
                 (("greedy", high), "baseline_wells+v2_est", "Learned high minus fixed baseline (v2 estimator)"),
                 (("greedy", high), "baseline", "Learned high minus fixed baseline (as published)"),
                 ("rule_v2", "baseline_wells+v2_est", "Rule v2 minus fixed baseline (v2 estimator)"),
                 ("rule_v2", "baseline", "Rule v2 minus fixed baseline (as published)")]
        for x, y, label in comps:
            d, lo, hi, w = s.diff(x, y, boots)
            L.append(f"| {label} | {d:+.3f} | {lo:+.3f} to {hi:+.3f} | {w:.0%} |")
        per_seed = []
        for p_hi, p_lo in zip(s.group(("greedy", high)), s.group(("greedy", low))):
            per_seed.append(f"{p_hi.split('_')[1]} {1 - s.mse[p_hi].sum() / s.mp.sum() - (1 - s.mse[p_lo].sum() / s.mp.sum()):+.3f}")
        L.append(f"\nHigh minus low by training seed: {', '.join(per_seed)}.\n")
    # training effort
    L.append("\n## Training effort (per training seed; 3 seeds ran in parallel, 1 CPU thread each)\n")
    L.append("| Checkpoint | Gradient updates | Simulated campaigns | Wells replayed | CPU minutes (mean, range) |")
    L.append("|---|---|---|---|---|")
    for ep in eps:
        sv = [m["saved"][str(ep)] for m in metas]
        cpu = np.array([x["train_cpu_seconds"] for x in sv]) / 60
        L.append(f"| {ep} episodes | {sv[0]['updates']} | {ep} | {sv[0]['wells_replayed']:,} | "
                 f"{cpu.mean():.1f} ({cpu.min():.1f} to {cpu.max():.1f}) |")
    m0 = metas[0]
    L.append(f"\nPolicy: {m0['n_params']} parameters ({len(m0['code_sha256'])} code files hashed at training start). "
             f"Each update: {m0['batch']} campaigns x {m0['rollouts']} rollouts, Adam, learning rate {m0['lr']}. "
             f"Training lines: {m0['train_lines_eligible']}. CPU times include one monitoring play of the fixed "
             f"baseline per training campaign (1 estimator call per {m0['rollouts']} episodes), never used for "
             f"gradients. Machine: {m0['machine']['platform']}, {m0['machine']['cpus']} CPUs.\n")
    # training curve: sampled policy minus the fixed baseline's wells, same training campaigns
    L.append("## Training curve (training lines only)\n")
    L.append("Sampled policy minus the fixed baseline's wells (both with rule v2's estimator), on the same "
             "training campaigns, mean over seeds:\n")
    L.append("| Episodes | " + " | ".join(f"seed {k[4:]}" for k in logs) + " | Mean |")
    L.append("|---|" + "---|" * (len(logs) + 1))
    edges = [0] + [e for e in eps if e > 0]
    for a0, b0 in zip(edges[:-1], edges[1:]):
        vals = []
        for k, rs in logs.items():
            v = [float(r["mean_reward_minus_reference"]) for r in rs if a0 < int(r["episodes"]) <= b0]
            vals.append(np.mean(v))
        L.append(f"| {a0 + 1} to {b0} | " + " | ".join(f"{v:+.3f}" for v in vals) + f" | {np.mean(vals):+.3f} |")
    text = "\n".join(L) + "\n"
    path = os.path.join(a.out, "results", "RESULTS.md")
    with open(path, "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
