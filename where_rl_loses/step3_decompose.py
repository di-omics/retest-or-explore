"""Step 3: where the gap between rule v2 and RL (16,384 episodes) comes from, from out/replay.npz.

1. Plate-switch hybrids: the error cut when one planner plays the first k plates and the other plays the rest,
   with 95% intervals from resampling the 80 test lines (2,000 resamples, campaigns kept with their line).
2. The gap after each plate split by drug status: how many readings each planner gave the drug by then.
3. The first plate: what each planner tests first, and how the drugs it picks differ.
4. Later plates: when each planner repeats, and how surprising the repeated first readings were.
Every RL number is the mean over the 4 training seeds. Writes out/step3_decompose.json.
"""
import json, os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
z = np.load(os.path.join(HERE, "out", "replay.npz"))
seqs = [str(s) for s in z["seqs"]]
C = z["plates"][:, :, 2].astype(float)            # held-out plate C, (campaigns, drugs)
A = z["plates"][:, :, 0].astype(float)
prior = z["prior"].astype(float)
nc, nd = C.shape
D = float(z["mse_prior"].sum())                   # pooled denominator
mse = z["mse"]                                    # (campaigns, seqs, plates)
reads = z["reads"]                                # (campaigns, seqs, drugs, 2): plate of each reading, -1 = none
lines = z["line"]
uniq = sorted(set(lines))
li = np.array([uniq.index(x) for x in lines])
out = {}


def kind(name):
    return "".join("V" if x == "v2" else "R" for x in name.split("-"))


def seed_of(name):
    s = [x for x in name.split("-") if x.startswith("rl")]
    return int(s[0][2:]) if s else None


J = {}                                            # kind -> list of sequence indices (one per RL seed)
for j, s in enumerate(seqs):
    J.setdefault(kind(s), []).append(j)
V = J["VVVV"][0]
R = sorted(J["RRRR"], key=lambda j: seed_of(seqs[j]))

# 1. Hybrids ---------------------------------------------------------------------------------------------------
rng = np.random.default_rng(0)
cnt = rng.multinomial(len(uniq), np.full(len(uniq), 1 / len(uniq)), size=2000)      # (B, lines)
per_line_prior = np.bincount(li, weights=z["mse_prior"], minlength=len(uniq))
den_b = cnt @ per_line_prior


def kind_mse(k, plate=3):
    return np.mean([mse[:, j, plate] for j in J[k]], axis=0)                       # per campaign, seed mean


def cut(k, plate=3):
    return 100 * (1 - kind_mse(k, plate).sum() / D)


def diff_ci(k1, k2, plate=3):
    """cut(k1) - cut(k2) in points, with a 95% interval over resampled lines."""
    d = kind_mse(k2, plate) - kind_mse(k1, plate)
    per_line = np.bincount(li, weights=d, minlength=len(uniq))
    boot = 100 * (cnt @ per_line) / den_b
    return [round(100 * d.sum() / D, 6), round(float(np.quantile(boot, 0.025)), 6),
            round(float(np.quantile(boot, 0.975)), 6)]


hy = {k: [round(cut(k, p), 6) for p in range(4)] for k in J}
out["hybrids_error_cut_by_plate"] = hy
out["hybrid_differences_384_wells"] = {
    "rule_v2_minus_rl": diff_ci("VVVV", "RRRR"),
    "VRRR_minus_RRRR (rule v2 plans plate 1 only)": diff_ci("VRRR", "RRRR"),
    "VVVV_minus_RVVV (RL plans plate 1 only)": diff_ci("VVVV", "RVVV"),
    "VVVV_minus_VRRR (RL plans plates 2-4)": diff_ci("VVVV", "VRRR"),
    "RVVV_minus_RRRR (rule v2 plans plates 2-4 after RL's plate 1)": diff_ci("RVVV", "RRRR"),
    "VVVV_minus_VVRR (RL plans plates 3-4)": diff_ci("VVVV", "VVRR"),
    "VVVV_minus_VVVR (RL plans plate 4)": diff_ci("VVVV", "VVVR"),
}
out["rl_seeds_384_wells"] = {seqs[j]: round(100 * (1 - mse[:, j, 3].sum() / D), 6) for j in R}
out["hybrid_by_seed_384_wells"] = {k: {seqs[j]: round(100 * (1 - mse[:, j, 3].sum() / D), 6) for j in J[k]}
                                   for k in ("VRRR", "RVVV", "VVRR", "VVVR", "RRVV", "RRRV")}

# 2. Gap by drug status after each plate ------------------------------------------------------------------------
preds = z["preds"].astype(float)                  # (campaigns, 5 pure: V, R0..R3, plates, drugs)


def n_reads(j, plate):
    r = reads[:, j]
    return ((r[..., 0] >= 0) & (r[..., 0] <= plate)).astype(int) + ((r[..., 1] >= 0) & (r[..., 1] <= plate)).astype(int)


status = {}
for plate in range(4):
    se_v = (preds[:, 0, plate] - C) ** 2
    nv = n_reads(V, plate)
    tab = {}
    for s, j in enumerate(R):
        se_r = (preds[:, 1 + s, plate] - C) ** 2
        nr = n_reads(j, plate)
        for a in range(3):
            for b in range(3):
                m = (nv == a) & (nr == b)
                if not m.any():
                    continue
                t = tab.setdefault(f"rule v2 {a} / RL {b}", [0.0, 0.0])
                t[0] += 100 * ((se_r - se_v) * m).sum() / nd / D / len(R)        # points of the gap
                t[1] += m.sum() / nc / len(R)                                     # drugs per campaign
    status[f"plate {plate + 1} ({96 * (plate + 1)} wells)"] = {
        k: dict(gap_points=round(v[0], 6), drugs_per_campaign=round(v[1], 6)) for k, v in tab.items()}
out["gap_by_drug_status"] = status

# 3. The first plate ---------------------------------------------------------------------------------------------
first_v = reads[:, V, :, 0] == 0                                     # (campaigns, drugs)
first_r = np.stack([reads[:, j, :, 0] == 0 for j in R])             # (seeds, campaigns, drugs)
feat = dict(
    prior_effect=prior,
    between_line_sd=z["line_sd"].astype(float),
    plate_noise_sd=z["plate_sd"].astype(float),
    rule_v2_effect_var_over_noise_var=(z["v2_V0"] / z["v2_v0"]).astype(float),
    rule_v2_value_of_first_test=z["v2_voi0"].astype(float),
    prior_error_sq_on_plate_C=(prior - C) ** 2,
    first_reading_surprise_abs_z=np.abs(A - prior) / np.maximum(z["plate_sd"].astype(float), 0.05),
)
pick = {}
for name, x in feat.items():
    pick[name] = dict(all_drugs=round(float(x.mean()), 6), rule_v2_first_plate=round(float(x[first_v].mean()), 6),
                      rl_first_plate=round(float(np.mean([x[f].mean() for f in first_r])), 6))
out["first_plate_picks_mean"] = pick
ov = np.mean([(first_v & f).sum(1).mean() for f in first_r])
out["first_plate_overlap_drugs_of_96"] = round(float(ov), 6)
out["first_plate_overlap_by_seed"] = [round(float((first_v & f).sum(1).mean()), 6) for f in first_r]
# share of rule v2's own expected value captured by RL's first plate (rule v2's model, so biased toward v2)
voi = z["v2_voi0"].astype(float)
out["first_plate_value_share_rl_over_v2"] = round(float(np.mean(
    [(voi * f).sum() / (voi * first_v).sum() for f in first_r])), 4)
# how RL ranks drugs before any reading, against rule v2's value of a first test (Spearman, per campaign)


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


sc = z["rl_score0"].astype(float)
out["first_plate_rank_corr_rl_score_vs_v2_value"] = round(float(np.mean(
    [spearman(sc[c, s], voi[c]) for c in range(nc) for s in range(len(R))])), 3)
# rule v2's value of a first test, ranked: where do RL's first-plate drugs sit in rule v2's ranking?
rank_v = np.argsort(np.argsort(-voi, axis=1), axis=1)                # 0 = most valuable for rule v2
out["first_plate_rl_picks_in_v2_ranking"] = dict(
    share_in_v2_top96=round(float(np.mean([(rank_v[f] < 96).mean() for f in first_r])), 6),
    share_in_v2_top192=round(float(np.mean([(rank_v[f] < 192).mean() for f in first_r])), 6),
    share_below_v2_rank288=round(float(np.mean([(rank_v[f] >= 288).mean() for f in first_r])), 6))

# 4. Later plates: repeats ---------------------------------------------------------------------------------------
rep = {}
for label, js in (("rule_v2", [V]), ("rl", R)):
    per_plate, surprise, tested_by_end, repeated = [], [], [], []
    for j in js:
        r2 = reads[:, j, :, 1]
        per_plate.append([float((r2 == p).sum(1).mean()) for p in range(4)])
        z1 = feat["first_reading_surprise_abs_z"]
        surprise.append(float(z1[r2 >= 0].mean()))
        tested_by_end.append(float((reads[:, j, :, 0] >= 0).sum(1).mean()))
        repeated.append(float((r2 >= 0).sum(1).mean()))
    rep[label] = dict(repeats_on_plate=[round(x, 6) for x in np.mean(per_plate, 0)],
                      drugs_tested_by_384=round(float(np.mean(tested_by_end)), 6),
                      drugs_repeated_by_384=round(float(np.mean(repeated)), 6),
                      repeated_drugs_mean_abs_z_first_reading=round(float(np.mean(surprise)), 6))
out["repeats"] = rep
same_final = np.mean([((reads[:, V, :, 0] >= 0) == (reads[:, j, :, 0] >= 0)).mean() for j in R])
out["share_of_drugs_with_same_tested_status_at_384"] = round(float(same_final), 6)
out["same_tested_status_by_seed"] = [round(float(((reads[:, V, :, 0] >= 0) == (reads[:, j, :, 0] >= 0)).mean()), 6)
                                     for j in R]

with open(os.path.join(HERE, "out", "step3_decompose.json"), "w") as f:
    json.dump(out, f, indent=1)
print(json.dumps(out, indent=1))
