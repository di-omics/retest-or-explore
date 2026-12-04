"""One decision trace: a plate where the frozen high-budget policy chose an independent repeat over a new
measurement, replayed with historical PRISM plates.

Selection, fixed before evaluation: training seed 0, high budget, deterministic policy; the first untouched
evaluation line by DepMap ID; campaign seed 11; the first plate from plate 2 on where the policy put a repeat
on the plate while leaving a new drug off it. X = the chosen repeat with the highest score; Y = the new drug
left off with the highest score. (If no plate has that, the reverse: the best repeat left off versus the
lowest-scoring new drug chosen.) The score gap is split across features by integrated gradients from Y's
features to X's. Then both choices are replayed as one extra well on the state before that plate, with
the shared estimator (rule v2's), against plate C (held out, never shown to any policy). Drug library,
noise and priors come from the training-only reference pool, as in the evaluation.

Usage: python -m rl.trace [--out rl/out] [--smoke]   (writes OUT/results/trace.txt)
--smoke uses the first training line instead, to test the code path without touching an evaluation line.
"""
import argparse, copy, os, warnings
warnings.filterwarnings("ignore")

import numpy as np

from pilot.env import Campaign, Data
from rl.common import DATA, POOL, ROOT, ROUNDS, SPLIT, WELLS, PoolData, load_json, load_rule
from rl.policy import FEATURES, MLPPolicy, features


def integrated_gradients(pol, x0, x1, steps=256):
    """Split score(x1) - score(x0) across features (sums to the gap up to discretisation)."""
    al = (np.arange(steps) + 0.5) / steps
    xs = x0[None, :] + al[:, None] * (x1 - x0)[None, :]
    h = np.tanh(xs @ pol.p["W1"] + pol.p["b1"])
    grad = ((1 - h ** 2) * pol.p["w2"][None, :]) @ pol.p["W1"].T
    return (x1 - x0) * grad.mean(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="rl/out")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    frozen = load_json(os.path.join(a.out, "frozen_policies.json"))
    ck = frozen["checkpoints"]["0"][str(frozen["high_episodes"])]
    pol = MLPPolicy.load(os.path.join(ROOT, ck["file"]))
    est = load_rule("agent_work/rule_v2.py")
    split = load_json(SPLIT)
    line_id = sorted(split["train" if a.smoke else "new_eval_untouched"])[0]
    d = PoolData(Data(DATA), split["train"])          # library, noise and priors from training lines only
    L = int(np.flatnonzero(d.depmap_id == line_id)[0])
    c = Campaign(d, L, POOL, ROUNDS, WELLS, seed=11)
    st = c.state
    found, fallback = None, None
    while st.round < st.rounds:
        cand, X = features(st)
        s, _ = pol.forward(X)
        top = np.argsort(-s, kind="stable")[:min(WELLS, cand.size)]
        chosen = np.zeros(cand.size, bool)
        chosen[top] = True
        is_rep = X[:, FEATURES.index("repeat")] == 1
        if st.round >= 1:
            a_rep, b_new = np.flatnonzero(chosen & is_rep), np.flatnonzero(~chosen & ~is_rep)
            if a_rep.size and b_new.size:
                found = (copy.deepcopy(st), cand, X, s, a_rep[np.argmax(s[a_rep])], b_new[np.argmax(s[b_new])],
                         np.sort(s)[::-1][len(top) - 1], "repeat chosen over a new measurement")
                break
            a_rep, b_new = np.flatnonzero(~chosen & is_rep), np.flatnonzero(chosen & ~is_rep)
            if fallback is None and a_rep.size and b_new.size:
                fallback = (copy.deepcopy(st), cand, X, s, a_rep[np.argmax(s[a_rep])], b_new[np.argmin(s[b_new])],
                            np.sort(s)[::-1][len(top) - 1], "new measurement chosen over a repeat")
        c.run_round(cand[top])
    found = found or fallback
    out = []
    if found is None:
        out.append("No plate offered a choice between a repeat and a new measurement.")
    else:
        st0, cand, X, s, ix, iy, cut, kind = found
        i, j = int(cand[ix]), int(cand[iy])
        C = c.plates[:, 2]
        n_rep = int((X[:, 0] == 1).sum())
        out.append(f"Line {line_id} ({d.ccle_name[L] or 'no CCLE name'}; tissue: {st0.tissue}), campaign seed 11, "
                   f"plate {st0.round + 1} of {st0.rounds}: {cand.size} candidates ({n_rep} possible repeats), 96 wells.")
        out.append(f"Policy: training seed 0, {frozen['high_episodes']} training episodes, deterministic. Case: {kind}.\n")
        for tag, k, q in (("X (repeat candidate)", i, ix), ("Y (new candidate)", j, iy)):
            seen = st0.seen[k]
            out.append(f"{tag}: {st0.drug_names[k]} ({st0.moa[k] or 'no mechanism label'})")
            out.append(f"   prior {st0.prior[k]:+.2f}, between-line SD {np.sqrt(st0.tau2()[k]):.2f}, plate noise SD "
                       f"{st0.plate_sd[k]:.2f}; plates read so far: " + (", ".join(f"{v:+.2f}" for v in seen) or "none"))
            out.append(f"   policy score {s[q]:+.3f} (plate cut-off {cut:+.3f})")
        ig = integrated_gradients(pol, X[iy], X[ix])
        out.append(f"\nWhy X scored {s[ix] - s[iy]:+.3f} versus Y (integrated gradients, sums to {ig.sum():+.3f}):")
        for f in np.argsort(-np.abs(ig))[:5]:
            out.append(f"   {FEATURES[f]:22s} X {X[ix, f]:+.2f}  Y {X[iy, f]:+.2f}  contribution {ig[f]:+.3f}")
        base = np.array(est.predict(st0))
        out.append("\nReplay of the two choices as one extra well, from the state before this plate "
                   "(historical readings; plate C is held out):")
        out.append(f"   before: estimates X {base[i]:+.2f}, Y {base[j]:+.2f}; plate C reads X {C[i]:+.2f}, Y {C[j]:+.2f}; "
                   f"squared error on X and Y {(base[i] - C[i]) ** 2 + (base[j] - C[j]) ** 2:.2f}")
        for label, k in (("repeat X", i), ("test new Y", j)):
            st1 = copy.deepcopy(st0)
            reading = float(c.plates[k, len(st1.seen[k])])
            st1.seen[k].append(reading)
            e = np.array(est.predict(st1))
            out.append(f"   {label:11s} reads {reading:+.2f} -> estimates X {e[i]:+.2f}, Y {e[j]:+.2f}; squared error "
                       f"on X and Y {(e[i] - C[i]) ** 2 + (e[j] - C[j]) ** 2:.2f}; on all 384 drugs "
                       f"{np.sum((e - C) ** 2):.1f} (before {np.sum((base - C) ** 2):.1f})")
    text = "\n".join(out) + "\n"
    path = os.path.join(a.out, "results", "trace.txt")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
