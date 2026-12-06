"""Report the scaling benchmark from the plate-by-plate test results, by the frozen plan's rules.

Error E(w) after w wells is pooled over campaigns: sum of MSE / sum of prior MSE (E(0) = 1). The error cut is
1 - E, the share of the prior's error that the screen removed (v0's skill). Intervals resample test lines
(each keeps its 3 campaigns), 4000 draws, numpy default_rng(0), as in the replay pilot; for RL means over
training seeds, each draw also resamples the seeds (default_rng(1)).

Usage: python -m scaling.report [--out scaling/out] [--smoke]
Writes scaling/out/results/RESULTS.md and summary.json (smoke: smoke_RESULTS.md, smoke_summary.json).
"""
import argparse, csv, glob, json, os

import numpy as np

from scaling.common import PLAN, load_json

LABEL = {"screen_once": "Fixed sampling (screen each drug once)", "standard_rule": "Standard repeat rule (2 SD)",
         "rule_v2": "Rule v2 planner (strongest scripted)"}
SCRIPTED = ["screen_once", "standard_rule", "rule_v2"]
W = np.array([0.0, 96.0, 192.0, 288.0, 384.0])
DRAWS = 4000


def load(paths):
    rows = [r for p in paths for r in csv.DictReader(open(p))]
    key = lambda r: r["planner"] if r["planner"] != "rl" else ("rl", int(r["policy_seed"]), int(r["train_episodes"]))
    lines = sorted({r["line"] for r in rows})
    cseeds = sorted({int(r["campaign_seed"]) for r in rows})
    li, si = {l: i for i, l in enumerate(lines)}, {s: i for i, s in enumerate(cseeds)}
    keys = sorted({key(r) for r in rows}, key=str)
    shape = (len(lines), len(cseeds), 4)
    mse = {k: np.full(shape, np.nan) for k in keys}
    rep = {k: np.full(shape, np.nan) for k in keys}
    mp = np.full(shape[:2], np.nan)
    for r in rows:
        k, i, j, p = key(r), li[r["line"]], si[int(r["campaign_seed"])], int(r["plate"]) - 1
        if not np.isnan(mse[k][i, j, p]):
            raise SystemExit(f"duplicate row: {k} {r['line']} {r['campaign_seed']} plate {r['plate']}")
        mse[k][i, j, p], rep[k][i, j, p] = float(r["mse"]), int(r["drugs_repeated"])
        v = float(r["mse_prior"])
        if not (np.isnan(mp[i, j]) or mp[i, j] == v):
            raise SystemExit("prior error differs between planners on the same campaign")
        mp[i, j] = v
    missing = [str(k) for k in keys if not np.isfinite(mse[k]).all()]
    if missing or not np.isfinite(mp).all():
        raise SystemExit(f"incomplete results for {missing}")
    return lines, cseeds, mse, rep, mp


def wells_to(E, T):
    """First well count with E <= T, linear between plate ends, E(0) = 1; inf if not reached by 384 wells."""
    Ef = np.concatenate([np.ones(E.shape[:-1] + (1,)), E], axis=-1)
    below = Ef <= T
    k = np.argmax(below, axis=-1)
    reached = below.any(axis=-1)
    k = np.where(reached, np.maximum(k, 1), 1)
    a = np.take_along_axis(Ef, (k - 1)[..., None], -1)[..., 0]
    b = np.take_along_axis(Ef, k[..., None], -1)[..., 0]
    w = W[k - 1] + (a - T) / np.where(a > b, a - b, 1.0) * 96.0
    return np.where(reached, w, np.inf)


def q(x):
    lo, hi = np.quantile(x, [0.025, 0.975], method="inverted_cdf", axis=0)
    return lo, hi


def fmt_w(w):
    return ">384" if not np.isfinite(w) else f"{w:.0f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="scaling/out")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    plan = load_json(PLAN)
    res = os.path.join(a.out, "results")
    paths = [os.path.join(res, "smoke_plates.csv")] if a.smoke else sorted(glob.glob(os.path.join(res, "plates_stage*.csv")))
    lines, cseeds, mse, rep, mp = load(paths)
    T = plan["target"]["value"]
    n = len(lines)
    rl = sorted({k for k in mse if isinstance(k, tuple)}, key=lambda k: (k[2], k[1]))
    budgets = sorted({k[2] for k in rl})
    seeds = sorted({k[1] for k in rl})

    S = {k: v.sum(axis=1) for k, v in mse.items()}          # per line, summed over its campaigns: (lines, plates)
    MP = mp.sum(axis=1)
    rng = np.random.default_rng(0)
    C = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(DRAWS)]).astype(float)
    rng_s = np.random.default_rng(1)
    SI = np.stack([rng_s.integers(0, len(seeds), len(seeds)) for _ in range(DRAWS)]) if seeds else None
    E_pt = {k: S[k].sum(0) / MP.sum() for k in S}
    E_bt = {k: (C @ S[k]) / (C @ MP)[:, None] for k in S}  # (draws, plates)
    ratio = {k: mse[k] / mp[..., None] for k in mse}         # per campaign

    series, E_pt_s, E_bt_s, reps_s, share_s = [], {}, {}, {}, {}
    for k in SCRIPTED:
        if k in mse:
            series.append(k)
            E_pt_s[k], E_bt_s[k] = E_pt[k], E_bt[k]
            reps_s[k] = rep[k][..., -1].mean()
            share_s[k] = (ratio[k] <= T).mean(axis=(0, 1))
    for B in budgets:
        name = f"rl_{B}"
        ks = [("rl", s, B) for s in seeds]
        series.append(name)
        E_pt_s[name] = np.mean([E_pt[k] for k in ks], axis=0)
        A = np.stack([E_bt[k] for k in ks])                  # (seeds, draws, plates)
        E_bt_s[name] = A[SI.T, np.arange(DRAWS)].mean(axis=0)
        reps_s[name] = np.mean([rep[k][..., -1].mean() for k in ks])
        share_s[name] = np.mean([(ratio[k] <= T).mean(axis=(0, 1)) for k in ks], axis=0)
    def label(s):
        return LABEL[s] if s in LABEL else f"RL, {int(s[3:]):,} episodes (mean of {len(seeds)} seeds)"
    cut = lambda E: 1.0 - E

    # Training compute per budget, from the training runs' own logs.
    cpu = {}
    for B in budgets:
        vals = []
        for s in seeds:
            mpath = os.path.join(a.out, "runs", f"seed{s}", "meta.json")
            if os.path.exists(mpath):
                saved = load_json(mpath)["saved"].get(str(B))
                if saved:
                    vals.append(saved["train_cpu_seconds"] / 60)
        cpu[B] = float(np.mean(vals)) if vals else float("nan")

    summary = dict(test_lines=n, campaigns=n * len(cseeds), campaign_seeds=cseeds, target_E=T,
                   target_error_cut=round(1 - T, 6), series={})
    for s in series:
        lo, hi = q(cut(E_bt_s[s]))
        wpt = float(wells_to(E_pt_s[s], T))
        wb = wells_to(E_bt_s[s], T)
        wlo, whi = q(wb)
        summary["series"][s] = dict(label=label(s), error_by_plate=[round(float(x), 6) for x in E_pt_s[s]],
                                    error_cut_by_plate=[round(float(1 - x), 6) for x in E_pt_s[s]],
                                    error_cut_384_lo=round(float(lo[-1]), 6), error_cut_384_hi=round(float(hi[-1]), 6),
                                    wells_to_target=wpt, wells_to_target_lo=float(wlo), wells_to_target_hi=float(whi),
                                    share_of_draws_reaching_target=float(np.isfinite(wb).mean()),
                                    repeats_per_campaign=round(float(reps_s[s]), 1),
                                    share_of_campaigns_at_or_below_target=[round(float(x), 4) for x in share_s[s]])
    per_seed = {}
    for k in rl:
        lo, hi = q(cut(E_bt[k][:, -1]))
        per_seed[f"seed{k[1]}_{k[2]}"] = dict(seed=k[1], episodes=k[2], error_cut_384=round(float(cut(E_pt[k][-1])), 6),
                                              lo=round(float(lo), 6), hi=round(float(hi), 6),
                                              repeats_per_campaign=round(float(rep[k][..., -1].mean()), 1))
    summary["rl_per_seed"] = per_seed
    summary["rl_train_cpu_minutes_mean_over_seeds"] = {str(B): round(cpu[B], 1) for B in budgets}

    def diff(x, y):        # error cut of x minus error cut of y at 384 wells
        d_pt = float(E_pt_s[y][-1] - E_pt_s[x][-1])
        d_bt = E_bt_s[y][:, -1] - E_bt_s[x][:, -1]
        lo, hi = q(d_bt)
        return dict(diff=round(d_pt, 6), lo=round(float(lo), 6), hi=round(float(hi), 6))

    pairs = {}
    for x in series:
        for y in series:
            if x != y:
                pairs[f"{x} - {y}"] = diff(x, y)
    summary["paired_error_cut_384"] = pairs

    # Decision rules, as frozen in the plan.
    top = max(series, key=lambda s: 1 - E_pt_s[s][-1])
    ties = [s for s in series if s != top and pairs[f"{top} - {s}"]["lo"] <= 0]
    summary["winner"] = dict(top=top, wins=not ties, tied_with=ties)
    rlb = [f"rl_{B}" for B in budgets]
    plateau = None
    for i, b in enumerate(rlb):
        if all(pairs[f"{c} - {b}"]["lo"] <= 0 for c in rlb[i + 1:]):
            plateau = b
            break
    summary["rl_plateau"] = dict(budget=int(plateau[3:]) if plateau else None,
                                 is_largest_budget=bool(plateau == rlb[-1]) if plateau else None)

    # RESULTS.md
    out = ["# Retest or explore: scaling RL, plate by plate", "",
           ("SMOKE TEST ON TRAINING LINES, NOT RESULTS. " if a.smoke else "") +
           f"{n} {'training' if a.smoke else 'fresh test'} lines x {len(cseeds)} campaigns = {n * len(cseeds)} campaigns; 384 drugs, 4 plates of "
           "96 wells; every planner plays the same campaigns, every reading (first test or repeat) takes one well, "
           "a repeat is a real independent replicate plate, and rule v2's estimator makes every prediction. "
           "Historical PRISM readings replayed; no experiment ran. Error cut = share of the prior's error removed "
           "(pooled over campaigns). Intervals: 95%, resampling test lines (and training seeds for RL means).", "",
           f"Prespecified error level (frozen before training, from fixed sampling on the training lines): "
           f"E = {T:.4f}, an error cut of {100 * (1 - T):.1f}%.", "",
           "## Error cut by plate", "",
           "| Planner | 96 wells | 192 | 288 | 384 (95% interval) | Wells to reach the error level | Repeats per campaign |",
           "|---|---|---|---|---|---|---|"]
    for s in series:
        d = summary["series"][s]
        c = [100 * x for x in d["error_cut_by_plate"]]
        out.append(f"| {d['label']} | {c[0]:.1f}% | {c[1]:.1f}% | {c[2]:.1f}% | {c[3]:.1f}% ({100 * d['error_cut_384_lo']:.1f} "
                   f"to {100 * d['error_cut_384_hi']:.1f}) | {fmt_w(d['wells_to_target'])} ({fmt_w(d['wells_to_target_lo'])} "
                   f"to {fmt_w(d['wells_to_target_hi'])}) | {d['repeats_per_campaign']:.0f} |")
    out += ["", "Wells to reach the error level: linear between plate ends; '>384' = not reached within the "
            "budget (the interval's end shows how often that happens across resamples).", "",
            "## RL training budget", "",
            "| Episodes | Training CPU min (mean per seed) | Error cut at 384 wells, mean of seeds | Minus fixed sampling | "
            "Minus standard rule | Minus rule v2 planner | " + " | ".join(f"Seed {s}" for s in seeds) + " |",
            "|---|---|---|---|---|---|" + "---|" * len(seeds)]
    for B in budgets:
        s = f"rl_{B}"
        d = summary["series"][s]
        cells = []
        for y in SCRIPTED:
            p = pairs.get(f"{s} - {y}")
            cells.append(f"{100 * p['diff']:+.2f} ({100 * p['lo']:+.2f} to {100 * p['hi']:+.2f})" if p else "")
        ps = [per_seed[f"seed{t}_{B}"] for t in seeds]
        out.append(f"| {B:,} | {cpu[B]:.1f} | {100 * d['error_cut_by_plate'][-1]:.2f}% ({100 * d['error_cut_384_lo']:.2f} to "
                   f"{100 * d['error_cut_384_hi']:.2f}) | " + " | ".join(cells) + " | "
                   + " | ".join(f"{100 * p['error_cut_384']:.2f}%" for p in ps) + " |")
    out += ["", "Differences are in error-cut points at 384 wells (RL minus the scripted planner).", "",
            "Each RL budget against the next larger ones (error-cut points at 384 wells):", ""]
    for i, b in enumerate(rlb):
        for c in rlb[i + 1:]:
            p = pairs[f"{c} - {b}"]
            out.append(f"- {int(c[3:]):,} minus {int(b[3:]):,} episodes: {100 * p['diff']:+.2f} "
                       f"({100 * p['lo']:+.2f} to {100 * p['hi']:+.2f})")
    out += ["", "## Decisions, by the rules frozen in the plan", ""]
    w = summary["winner"]
    out.append(f"- Winner at 384 wells: {label(w['top'])}, " + ("ahead of every other planner (all 95% intervals "
               "above 0)." if w["wins"] else "tied (95% interval includes 0) with " + "; ".join(label(t) for t in w["tied_with"]) + "."))
    pl = summary["rl_plateau"]
    if pl["budget"] is None:
        out.append("- RL plateau: no budget qualifies.")
    elif pl["is_largest_budget"]:
        out.append(f"- RL plateau: not reached; {pl['budget']:,} episodes, the largest budget, is the first with "
                   "no larger budget to beat it.")
    else:
        out.append(f"- Extra RL training stops helping at {pl['budget']:,} episodes: no larger budget beats it "
                   "(every 95% interval includes 0 or lies below it).")
    out += ["", "## Share of campaigns at or below the error level, by plate", "",
            "| Planner | 96 wells | 192 | 288 | 384 |", "|---|---|---|---|---|"]
    for s in series:
        sh = summary["series"][s]["share_of_campaigns_at_or_below_target"]
        out.append(f"| {label(s)} | " + " | ".join(f"{100 * x:.0f}%" for x in sh) + " |")
    text = "\n".join(out) + "\n"
    prefix = "smoke_" if a.smoke else ""
    with open(os.path.join(res, prefix + "RESULTS.md"), "w") as f:
        f.write(text)
    with open(os.path.join(res, prefix + "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(text)


if __name__ == "__main__":
    main()
