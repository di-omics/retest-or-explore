"""Step 5: which plate's decisions carry the gap, and what RL does differently on the last plate.

1. Plate by plate hand-over, both ways, with 95% intervals over resampled test lines:
   rule v2 throughout, then RL takes over plate 4, plates 3-4, 2-4, all (VVVV, VVVR, VVRR, VRRR, RRRR), and
   RL throughout, then rule v2 takes over plate 4, plates 3-4, 2-4, all (RRRR, RRRV, RRVV, RVVV, VVVV).
2. The last plate from the same state: VVVV against VVVR (rule v2's first 3 plates, then either planner), and
   RRRV against RRRR (RL's first 3 plates, then either planner). Counts of repeats and new tests on plate 4, the
   gap at 384 wells split by what each planner did with each drug on plate 4, and what the chosen drugs look like.
3. Rule v2's own value of information for both last plates, recomputed from the exact state after plate 3
   (rule v2's model, so it favours rule v2's choices by construction: a lens, not a referee).
Writes out/step5_last_plate.json.
"""
import json, os, sys, warnings
warnings.filterwarnings("ignore")
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

from scaling.common import SPLIT, campaign, load_json, load_rule, pool_data  # noqa: E402

_W = {}


def _init(train):
    warnings.filterwarnings("ignore")
    _W["d"] = pool_data(train)
    _W["v2"] = load_rule("agent_work/rule_v2.py")


def _values(task):
    """Rule v2's value of each possible plate-4 well (first test or repeat) at the state after plate 3."""
    line, seed, n_reads = task                       # n_reads: (states, drugs) readings through plate 3
    _, base = campaign(_W["d"], line, seed)
    out, cache = [], {}
    for k in n_reads:
        if k.tobytes() in cache:
            out.append(cache[k.tobytes()])
            continue
        st = base.state
        st.round = 3
        st.seen = [list(base.plates[i, :k[i]]) for i in range(len(k))]
        v2 = _W["v2"]
        prior, att, kk, ybar, m, V, v, vb = v2._line(st)
        V = V + vb
        cand = np.flatnonzero(att < 2)
        val = np.full(len(att), np.nan)
        val[cand] = v2._voi(m[cand], V[cand], np.zeros(cand.size), v[cand], kk[cand], ybar[cand])
        cache[k.tobytes()] = val
        out.append(val)
    return np.stack(out)


def main():
    z = np.load(os.path.join(HERE, "out", "replay.npz"))
    seqs = [str(s) for s in z["seqs"]]
    mse, reads, se = z["mse"], z["reads"], z["se_final"].astype(float)
    nc, nd = se.shape[0], se.shape[2]
    D = float(z["mse_prior"].sum())
    lines = z["line"]
    uniq = sorted(set(lines))
    li = np.array([uniq.index(x) for x in lines])
    rng = np.random.default_rng(0)
    cnt = rng.multinomial(len(uniq), np.full(len(uniq), 1 / len(uniq)), size=2000)
    den_b = cnt @ np.bincount(li, weights=z["mse_prior"], minlength=len(uniq))
    out = {}

    def seq_names(kind, s):
        r = f"rl{s}"
        return "-".join("v2" if c == "V" else r for c in kind)

    def kind_mse(kind):
        return np.mean([mse[:, seqs.index(seq_names(kind, s)), 3] for s in range(4)], axis=0)

    def step(k_from, k_to):
        d = kind_mse(k_from) - kind_mse(k_to)                     # > 0: k_to has lower error
        boot = 100 * (cnt @ np.bincount(li, weights=d, minlength=len(uniq))) / den_b
        return dict(change_points=round(100 * d.sum() / D, 3), ci95=[round(float(np.quantile(boot, q)), 3)
                                                                     for q in (0.025, 0.975)],
                    lines_better=int((np.bincount(li, weights=d, minlength=len(uniq)) > 0).sum()))

    out["handover_rl_takes_over"] = {f"{a} -> {b}": step(a, b) for a, b in
                                     (("VVVV", "VVVR"), ("VVVR", "VVRR"), ("VVRR", "VRRR"), ("VRRR", "RRRR"))}
    out["handover_rule_v2_takes_over"] = {f"{a} -> {b}": step(a, b) for a, b in
                                          (("RRRR", "RRRV"), ("RRRV", "RRVV"), ("RRVV", "RVVV"), ("RVVV", "VVVV"))}

    # 2. The last plate from the same state ---------------------------------------------------------------------
    A, prior = z["plates"][:, :, 0].astype(float), z["prior"].astype(float)
    psd = np.maximum(z["plate_sd"].astype(float), 0.05)
    absz = np.abs(A - prior) / psd
    voi0 = z["v2_voi0"].astype(float)
    lsd = z["line_sd"].astype(float)

    def act4(j):
        """Action on plate 4 per drug: 0 none, 1 first test, 2 repeat."""
        r = reads[:, j]
        return np.where(r[..., 0] == 3, 1, np.where(r[..., 1] == 3, 2, 0))

    names = {0: "none", 1: "first test", 2: "repeat"}
    pairs = {}
    value_tasks = {}
    for label, v_kind, r_kind in (("after rule v2's 3 plates", "VVVV", "VVVR"),
                                  ("after RL's 3 plates", "RRRV", "RRRR")):
        tab, counts, feats = {}, [], []
        for s in range(4):
            jv, jr = seqs.index(seq_names(v_kind, s)), seqs.index(seq_names(r_kind, s))
            # identical state after plate 3
            assert np.array_equal(np.where(reads[:, jv] <= 2, reads[:, jv], -1),
                                  np.where(reads[:, jr] <= 2, reads[:, jr], -1))
            av, ar = act4(jv), act4(jr)
            gap = 100 * (se[:, jr] - se[:, jv]) / nd / D / 4     # points by which the rule's last plate is better
            for a in range(3):
                for b in range(3):
                    m = (av == a) & (ar == b)
                    if m.any():
                        t = tab.setdefault(f"rule v2 {names[a]} / RL {names[b]}", [0.0, 0.0])
                        t[0] += float(gap[m].sum())
                        t[1] += float(m.sum()) / nc / 4
            counts.append([float((av == 2).sum(1).mean()), float((av == 1).sum(1).mean()),
                           float((ar == 2).sum(1).mean()), float((ar == 1).sum(1).mean()),
                           float(((av > 0) & (av == ar)).sum(1).mean())])
            feats.append(dict(
                rule_new_value0=float(voi0[av == 1].mean()), rl_new_value0=float(voi0[ar == 1].mean()),
                rule_new_between_line_sd=float(lsd[av == 1].mean()), rl_new_between_line_sd=float(lsd[ar == 1].mean()),
                rule_repeat_abs_z=float(absz[av == 2].mean()), rl_repeat_abs_z=float(absz[ar == 2].mean()),
                untested_after_3_value0=float(voi0[(reads[:, jv, :, 0] == -1) | (reads[:, jv, :, 0] == 3)].mean())))
            value_tasks[(label, s)] = (jv, jr, av, ar)
        c = np.mean(counts, 0)
        pairs[label] = dict(
            gap_points=round(sum(v[0] for v in tab.values()), 3),
            plate4_rule_v2=dict(repeats=round(c[0], 1), first_tests=round(c[1], 1)),
            plate4_rl=dict(repeats=round(c[2], 1), first_tests=round(c[3], 1)),
            plate4_same_drug_same_action=round(c[4], 1),
            gap_by_plate4_action={k: dict(gap_points=round(v[0], 3), drugs_per_campaign=round(v[1], 1))
                                  for k, v in sorted(tab.items(), key=lambda kv: -abs(kv[1][0]))},
            chosen_drugs={k: round(float(np.mean([f[k] for f in feats])), 4) for k in feats[0]})
    out["last_plate"] = pairs

    # 3. Rule v2's value of both last plates, from the exact state after plate 3 --------------------------------
    split = load_json(SPLIT)
    tasks, keys = [], []
    for ci in range(nc):
        states, ks = [], []
        for (label, s), (jv, jr, av, ar) in value_tasks.items():
            r = reads[ci, jv]
            states.append(((r[:, 0] >= 0) & (r[:, 0] <= 2)).astype(int) + ((r[:, 1] >= 0) & (r[:, 1] <= 2)).astype(int))
            ks.append((label, s))
        tasks.append((str(lines[ci]), int(z["seed"][ci]), np.stack(states)))
        keys.append(ks)
    with Pool(6, initializer=_init, initargs=(split["train"],)) as p:
        vals = p.map(_values, tasks, chunksize=2)
    share = {}
    for ci in range(nc):
        for n, (label, s) in enumerate(keys[ci]):
            jv, jr, av, ar = value_tasks[(label, s)]
            val = vals[ci][n]
            sv, sr = np.nansum(val[av[ci] > 0]), np.nansum(val[ar[ci] > 0])
            d = share.setdefault(label, dict(v=[], r=[], rn=[], rr=[], vn=[], vr=[]))
            d["v"].append(sv)
            d["r"].append(sr)
            d["vn"].append(np.nansum(val[av[ci] == 1]))
            d["vr"].append(np.nansum(val[av[ci] == 2]))
            d["rn"].append(np.nansum(val[ar[ci] == 1]))
            d["rr"].append(np.nansum(val[ar[ci] == 2]))
    out["rule_v2_value_of_last_plate"] = {
        label: dict(rl_over_rule_v2=round(float(np.sum(d["r"]) / np.sum(d["v"])), 4),
                    rule_v2_from_repeats=round(float(np.sum(d["vr"]) / np.sum(d["v"])), 4),
                    rl_from_repeats=round(float(np.sum(d["rr"]) / np.sum(d["r"])), 4))
        for label, d in share.items()}
    with open(os.path.join(HERE, "out", "step5_last_plate.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
