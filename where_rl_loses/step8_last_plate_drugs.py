"""Step 8: what separates the drugs rule v2 re-tests on the last plate from the ones RL re-tests instead, from the
same state after plate 3 (both pairs of step 5). Means over campaigns and the 4 RL seeds.
Writes out/step8_last_plate_drugs.json."""
import json, os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
z = np.load(os.path.join(HERE, "out", "replay.npz"))
seqs = [str(s) for s in z["seqs"]]
reads = z["reads"]
A, B, C = (z["plates"][:, :, i].astype(float) for i in range(3))
prior = z["prior"].astype(float)
psd = np.maximum(z["plate_sd"].astype(float), 0.05)
lsd = z["line_sd"].astype(float)
ratio = (z["v2_V0"] / z["v2_v0"]).astype(float)          # rule v2's effect variance over plate noise variance, before data
feats = dict(
    plate_noise_sd=psd,
    between_line_sd=lsd,
    effect_over_noise_variance=ratio,
    first_reading_abs_z=np.abs(A - prior) / psd,
    first_reading_minus_prior=A - prior,
    abs_first_minus_held_out_C=np.abs(A - C),              # how far the single reading was from the held-out plate
    prior_effect=prior,
)


def name(kind, s):
    return "-".join("v2" if c == "V" else f"rl{s}" for c in kind)


out = {}
for label, kv, kr in (("after rule v2's 3 plates", "VVVV", "VVVR"), ("after RL's 3 plates", "RRRV", "RRRR")):
    groups = {"rule v2 repeats, RL does not": [], "RL repeats, rule v2 does not": [], "both repeat": [],
              "rule v2 first test, RL none": [], "RL first test, rule v2 none": []}
    for s in range(4):
        rv, rr = reads[:, seqs.index(name(kv, s))], reads[:, seqs.index(name(kr, s))]
        v_rep, r_rep = rv[..., 1] == 3, rr[..., 1] == 3
        v_new, r_new = rv[..., 0] == 3, rr[..., 0] == 3
        groups["rule v2 repeats, RL does not"].append(v_rep & ~r_rep)
        groups["RL repeats, rule v2 does not"].append(r_rep & ~v_rep)
        groups["both repeat"].append(v_rep & r_rep)
        groups["rule v2 first test, RL none"].append(v_new & ~(r_new | r_rep))
        groups["RL first test, rule v2 none"].append(r_new & ~(v_new | v_rep))
    tab = {}
    for g, masks in groups.items():
        tab[g] = dict(drugs_per_campaign=round(float(np.mean([m.sum(1).mean() for m in masks])), 6),
                      **{f: round(float(np.mean([x[m].mean() for m in masks])), 6) for f, x in feats.items()},
                      by_seed={f: [round(float(x[m].mean()), 6) for m in masks]
                               for f, x in feats.items() if f in ("plate_noise_sd", "prior_effect", "first_reading_abs_z")})
    out[label] = tab
out["all drugs"] = {f: round(float(x.mean()), 6) for f, x in feats.items()}
json.dump(out, open(os.path.join(HERE, "out", "step8_last_plate_drugs.json"), "w"), indent=1)
for label, tab in out.items():
    print(label)
    if label == "all drugs":
        print("   ", tab)
        continue
    for g, v in tab.items():
        print(f"   {g:32s}", {k: v[k] for k in v if k != "by_seed"})
        print(f"   {'':32s} by seed", v["by_seed"])
