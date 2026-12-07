"""RESULTS.md for this folder, built only from the JSON outputs in out/ (steps 2 to 10). Every number comes from
them and is rounded once here; the asserts stop the build if the data no longer support the text.

Usage (from the repo root): .venv/bin/python where_rl_loses/report.py
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
J = lambda n: json.load(open(os.path.join(HERE, "out", n)))
s2, s3, s4, s4b, s5, s7, s8, s10 = (J("step2_replay.json"), J("step3_decompose.json"), J("step4_check.json"),
                                    J("step4b_check.json"), J("step5_last_plate.json"), J("step7_training_trend.json"),
                                    J("step8_last_plate_drugs.json"), J("step10_intervals.json"))

cut = s10["error_cut_384"]                                   # score at 384 wells, all 16 plate assignments
V, R = s10["error_cut_by_plate"]["VVVV"], s10["error_cut_by_plate"]["RRRR"]
g = s10["gap_rule_v2_minus_rl"]
gap = g["points"]
sh, sh12, sh34 = s10["shapley_by_plate"], s10["shapley_plates_1_2"], s10["shapley_plates_3_4"]
V_TAKES = ["RRRR -> RRRV", "RRRV -> RRVV", "RRVV -> RVVV", "RVVV -> VVVV"]
R_TAKES = ["VVVV -> VVVR", "VVVR -> VVRR", "VVRR -> VRRR", "VRRR -> RRRR"]
ho_v, ho_r = s10["handover_rule_v2_takes_over"], s10["handover_rl_takes_over"]
lines_v, lines_r = s5["handover_rule_v2_takes_over"], s5["handover_rl_takes_over"]      # lines better (counts)
last, first, lmf, order = (s10["last_plate_swap_on_rl"], s10["first_plate_swap_on_rl"], s10["last_minus_first"],
                           s10["last_plate_order_effect"])
lv, lr = s5["last_plate"]["after rule v2's 3 plates"], s5["last_plate"]["after RL's 3 plates"]
val = s5["rule_v2_value_of_last_plate"]
f1 = s3["first_plate_picks_mean"]
t8r, t8v = s8["after RL's 3 plates"], s8["after rule v2's 3 plates"]
once = s7["screen_once"]
t0, t4k, t16, tv = s7["rl 0 episodes"], s7["rl 4096 episodes"], s7["rl 16384 episodes"], s7["rule_v2"]

f2 = lambda x: f"{x:.2f}"
sg = lambda x: f"{x:+.2f}"
pct = lambda x: f"{x:.2f}%"
pol = lambda v: ", ".join(f"{x:.2f}" for x in v)
act = lambda t, k: t["gap_by_plate4_action"][k]["gap_points"]


def ci(c):
    return f"{c[0]:+.2f} to {c[1]:+.2f}" if c[0] < 0 else f"{c[0]:.2f} to {c[1]:.2f}"


neg = lambda c: [-c[1], -c[0]]
lose4 = -ho_r["VVVV -> VVVR"]["points"]
rl_offset = act(lr, "rule v2 none / RL repeat") + act(lr, "rule v2 none / RL first test")
net_rep = act(lr, "rule v2 repeat / RL none") + act(lr, "rule v2 none / RL repeat")
net_first = act(lr, "rule v2 first test / RL none") + act(lr, "rule v2 none / RL first test")
neither = act(lr, "rule v2 none / RL none")
diff_wells = 96 - lr["plate4_same_drug_same_action"]
p4_16 = [v[3] for v in t16["repeats_on_plate_by_seed"].values()]
near = max(cut["VVVV"] - cut[k] for k in cut if k.endswith("VV"))        # rule v2 plans plates 3 and 4
far = min(cut["VVVV"] - cut[k] for k in cut if k.endswith("RR"))         # RL plans plates 3 and 4
close = min(range(4), key=lambda s: g["per_policy"][s])                  # the policy closest to rule v2
net_rep_v = act(lv, "rule v2 repeat / RL none") + act(lv, "rule v2 none / RL repeat")      # after rule v2's 3 plates
net_first_v = act(lv, "rule v2 first test / RL none") + act(lv, "rule v2 none / RL first test")
z_rl = t8r["RL repeats, rule v2 does not"]["by_seed"]["first_reading_abs_z"]
z_v2 = t8r["rule v2 repeats, RL does not"]["by_seed"]["first_reading_abs_z"]
reversed_z = sum(a < b for a, b in zip(z_rl, z_v2))                       # policies where RL's re-tests sat closer
early_untested = s3["gap_by_drug_status"]["plate 1 (96 wells)"]["rule v2 0 / RL 0"]["gap_points"]

# What the text relies on: stop if the data say otherwise.
assert abs(g["ci95"][0] - 0.4438) < 1e-4 and abs(g["ci95"][1] - 1.1478) < 1e-4      # the scaling run's interval
assert abs(sum(p["points"] for p in sh) - gap) < 1e-5
assert sh34["points"] > 0.75 * gap and sh34["ci95"][0] > 0 and sh[3]["ci95"][0] > 0 and sh[2]["ci95"][0] > 0
assert sh[0]["ci95"][0] < 0 < sh[0]["ci95"][1] and first["ci95"][0] < 0 < first["ci95"][1]
assert all(a > b for a, b in zip(sh34["per_policy"], sh12["per_policy"]))
assert last["ci95"][0] > 0 and all(x > 0 for x in last["per_policy"]) and neg(ho_r["VVVV -> VVVR"]["ci95"])[0] > 0
assert lmf["ci95"][0] > 0 and all(x > 0 for x in lmf["per_policy"])
assert order["ci95"][0] < 0 < order["ci95"][1]
assert near < 0.15 and far > 0.6 and net_rep > 0 and net_first > 0 and neither > 0
for t in (t8r, t8v):
    a_, b_ = t["rule v2 repeats, RL does not"]["by_seed"], t["RL repeats, rule v2 does not"]["by_seed"]
    assert all(b > a for a, b in zip(a_["plate_noise_sd"], b_["plate_noise_sd"]))
    assert all(b < a for a, b in zip(a_["prior_effect"], b_["prior_effect"]))
assert all(b > a for a, b in zip(t8r["rule v2 first test, RL none"]["by_seed"]["plate_noise_sd"],
                                 t8r["RL first test, rule v2 none"]["by_seed"]["plate_noise_sd"]))
for t in (lr, lv):
    top = max(t["gap_by_plate4_action"].items(), key=lambda kv: kv[1]["gap_points"])
    assert top[0] == "rule v2 repeat / RL none", top
assert t16["repeats_on_plate"][1] < t0["repeats_on_plate"][1]
assert net_rep_v > 0.8 * lv["gap_points"] and abs(net_first_v) < 0.25 * lv["gap_points"]
assert lv["plate4_rule_v2"]["first_tests"] < 0.2 * 96
assert reversed_z == 1 and abs(t8r["RL repeats, rule v2 does not"]["first_reading_abs_z"]
                               - t8r["rule v2 repeats, RL does not"]["first_reading_abs_z"]) < 0.25
assert early_untested > 0.5 * (V[0] - R[0])
assert s2["checked_plates"] == 4800 and s2["worst_abs_diff_vs_published"] < 1e-7
assert s4["hybrid_rerun"]["max_abs_diff_mse"] == 0.0 and s4b["max_abs_diff_mse"] == 0.0


def para(s):
    """One Markdown paragraph on one line, so that no wrapped line can start a list or a heading."""
    return " ".join(s.split())


def table(head, rows, strong=()):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] * len(head)) + "|"]
    for i, r in enumerate(rows):
        out.append("| " + " | ".join(f"**{c}**" if i in strong and c != "" else str(c) for c in r) + " |")
    return "\n".join(out)


md = []
md.append("# Where RL loses to rule v2")
md.append(para("""The scaling run's 4 RL policies at 16,384 training episodes against rule v2's planner, replayed on the
scaling run's 240 test campaigns with the 4 plates split between the 2 planners. Historical PRISM readings are
replayed; no experiment ran and nothing was trained. This analysis was not in the scaling run's frozen plan: it was
designed after those results, on the same 80 test lines, and its intervals are not adjusted for its many
comparisons. Built by `report.py` from the JSON files in `out/` ([method and rerun](README.md))."""))
md.append(para(f"""**RL loses to rule v2 in the endgame: most of the gap comes from plates 3 and 4, little from plate 1.** At 384 wells it trails rule v2 by
{f2(gap)} points ({pct(R[3])} against {pct(V[3])}; 95% interval {ci(g['ci95'])}). Split over the 4 plates
(section 1), plates 3 and 4 carry {f2(sh34['points'])} of those points, plate 2 {f2(sh[1]['points'])} and plate 1
{f2(sh[0]['points'])}. From the same state, RL's last-plate choices are worse than rule v2's by {f2(lose4)} to
{f2(last['points'])} points, depending on whose first 3 plates came before. RL trails most right after the first
plate ({f2(V[0] - R[0])} points), but its first-plate choices account for only {f2(sh[0]['points'])} points of the final
gap."""))
md.append(para(f"""On the last plate the 2 planners pick different drugs for about {diff_wells:.0f} of the 96 wells.
After RL's 3 plates, the {f2(lr['gap_points'])}-point last-plate gap sits in drugs rule v2 uses there and RL does
not: second readings ({sg(act(lr, "rule v2 repeat / RL none"))}
points) and first tests ({sg(act(lr, "rule v2 first test / RL none"))}), partly offset by RL's own picks
({sg(rl_offset)}), plus {sg(neither)} on drugs neither planner reads there (the estimator refits on every reading).
RL's picks run to drugs with more plate-to-plate noise and stronger effects on other lines."""))
md.append(para(f"""**What is measured.** A campaign is 1 cell line and 384 drugs, read in 4 plates of 96 wells; each
well is a drug's first test or its second reading. Rule v2 (here, its planner) is the strongest scripted planner,
written by the coding agent in v0, the benchmark's first round: it scores each possible well by how much the reading should improve the
predictions. RL is the scaling run's small learned planner: 4 policies (seeds 0 to 3), each trained for 16,384
episodes (simulated campaigns on 275 training lines), choosing wells by sampling and rewarded only for the campaign's
final score; here, as in the scaling run's evaluation, each plays its 96 top-scoring wells per plate. After each
plate the same estimator, rule v2's, predicts all 384 drugs, so only the choice of wells differs. The score is the
share of the prior's error that screening removes: the percent cut in squared error against a held-out replicate
plate, compared with predicting each drug by its median effect on other cell lines. It is written here in percent, as
in the scaling run's [RESULTS.md](../scaling/out/results/RESULTS.md) (the main README writes {R[3] / 100:.3f} for RL
and {V[3] / 100:.3f} for rule v2), and 1 point is 1 percentage point. Intervals follow the scaling run's own rule:
4,000 draws that resample the 80 test lines (each with its 3 campaigns) and the 4 policies; it reproduces the scaling
run's interval for the gap. For scale, never retesting reaches {pct(once['error_cut_384'])}, and RL's gap to rule v2
was {f2(tv['error_cut_384'] - t4k['error_cut_384'])} points at 4,096 training episodes."""))

# 1. Shapley split by plate
rows = [[f"Plate {p['plate']}", f2(p["points"]), ci(p["ci95"]), f"{100 * p['points'] / gap:.0f}%", pol(p["per_policy"])]
        for p in sh]
rows.append(["Plates 1 and 2", f2(sh12["points"]), ci(sh12["ci95"]), f"{100 * sh12['points'] / gap:.0f}%",
             pol(sh12["per_policy"])])
rows.append(["Plates 3 and 4", f2(sh34["points"]), ci(sh34["ci95"]), f"{100 * sh34['points'] / gap:.0f}%",
             pol(sh34["per_policy"])])
rows.append(["All 4 plates: the gap", f2(gap), ci(g["ci95"]), "100%", pol(g["per_policy"])])
md.append("## 1. Each plate's part of the gap")
md.append(para(f"""Each plate's part of the {f2(gap)}-point gap: the rise in the final score when rule v2 instead of
RL plans that plate, averaged over all 24 orders in which the 4 plates could be handed from RL to rule v2 one at a
time (a Shapley split, computed from all 16 assignments in section 3). The 4 parts add up to the gap."""))
md.append(table(["Plate", "Points", "95% interval", "Share", "By policy (seeds 0 to 3)"], rows, strong=(5,)))
md.append(para(f"""In every policy plates 3 and 4 carry more of the gap than plates 1 and 2
({f2(min(sh34['per_policy']))} to {f2(max(sh34['per_policy']))} points against {f2(min(sh12['per_policy']))} to
{f2(max(sh12['per_policy']))})."""))

# 2. Hand-over, plate by plate
rows = []
for name, kv, kr in zip(["Plate 4", "Plate 3", "Plate 2", "Plate 1"], V_TAKES, R_TAKES):
    a, b = ho_v[kv], ho_r[kr]
    rows.append([name, f2(a["points"]), ci(a["ci95"]), f2(-b["points"]), ci(neg(b["ci95"]))])
md.append("## 2. Handing over one plate at a time")
md.append(para("""Plates handed over from the last plate back: plate 4 alone, then plate 3 as well, and so on.
"Gained when rule v2 takes over": points gained when rule v2 also plans that plate of RL's campaigns. "Lost when RL
takes over": points lost when RL also plans that plate of rule v2's campaigns."""))
md.append(table(["Plate handed over", "Gained when rule v2 takes over", "95% interval", "Lost when RL takes over",
                 "95% interval"], rows))
md.append(para(f"""The first pair of columns is the cleaner test: rule v2 computes its choice from whatever state it is
given, so it plans RL's campaigns as it would its own, while in the second pair RL plans from states of rule v2's
campaigns, which its training never targeted. The 2 orders put the last plate at {f2(last['points'])} and {f2(lose4)}
points; their difference ({f2(order['points'])}, interval {ci(order['ci95'])}) is within the noise. Either way the
last plate matters more than the first: rule v2 planning only RL's last plate gains {f2(lmf['points'])} points more
than planning only its first (interval {ci(lmf['ci95'])}), and more in all 4 policies."""))

# 3. All 16 assignments
P = lambda c: "Rule v2" if c == "V" else "RL"
ks = sorted(cut, key=lambda k: -cut[k])
rows = []
for k in ks:
    d = s10["vs_rule_v2"].get(k)
    rows.append([P(k[0]), P(k[1]), P(k[2]), P(k[3]), pct(cut[k]), sg(d["points"]) if d else "",
                 ci(d["ci95"]) if d else ""])
md.append("## 3. All 16 assignments")
md.append(para("""Every way to give the 4 plates to the 2 planners, on the same 240 campaigns (80 test lines x 3), with the same readings and the same estimator. Score at 384 wells and its difference from rule v2 on every
plate, best first."""))
md.append(table(["Plate 1", "Plate 2", "Plate 3", "Plate 4", "Score", "vs rule v2", "95% interval"], rows,
                strong=(ks.index("VVVV"), ks.index("RRRR"))))
md.append(para(f"""RL rows are the mean of the 4 policies. Whenever rule v2 plans plates 3 and 4, the score is within
{f2(near)} points of rule v2's; whenever RL plans them, it is at least {f2(far)} points behind."""))

# 4. The last plate
md.append("## 4. The last plate, after the same first 3 plates")
md.append(table(["Plate 4 (96 wells)", "Second readings", "First tests", "Same drug in both"], [
    ["Rule v2's first 3 plates, rule v2 plans plate 4", f"{lv['plate4_rule_v2']['repeats']:.1f}",
     f"{lv['plate4_rule_v2']['first_tests']:.1f}", ""],
    ["Rule v2's first 3 plates, RL plans plate 4", f"{lv['plate4_rl']['repeats']:.1f}", f"{lv['plate4_rl']['first_tests']:.1f}",
     f"{lv['plate4_same_drug_same_action']:.1f}"],
    ["RL's first 3 plates, rule v2 plans plate 4", f"{lr['plate4_rule_v2']['repeats']:.1f}",
     f"{lr['plate4_rule_v2']['first_tests']:.1f}", ""],
    ["RL's first 3 plates, RL plans plate 4", f"{lr['plate4_rl']['repeats']:.1f}", f"{lr['plate4_rl']['first_tests']:.1f}",
     f"{lr['plate4_same_drug_same_action']:.1f}"]]))
md.append(para("""Wells per campaign, mean of the 4 policies. After RL's 3 plates both planners split plate 4 about the
same way; they differ in which drugs they pick."""))
md.append(para(f"""From RL's state after 3 plates (score {pct(R[2])}), RL's own last plate adds {f2(R[3] - R[2])} points
and rule v2's would add {f2(cut['RRRV'] - R[2])}. From rule v2's state (score {pct(V[2])}), rule v2's last plate adds
{f2(V[3] - V[2])} and RL's would add {f2(cut['VVVR'] - V[2])}."""))
names = {"rule v2 repeat / RL none": "Second reading by rule v2, not RL",
         "rule v2 first test / RL none": "First test by rule v2, not RL",
         "rule v2 none / RL repeat": "Second reading by RL, not rule v2",
         "rule v2 none / RL first test": "First test by RL, not rule v2",
         "rule v2 none / RL none": "Used by neither on plate 4"}
rows, same_n, same_p = [], 0.0, 0.0
for k, v in lr["gap_by_plate4_action"].items():
    if k in names:
        rows.append([names[k], f"{v['drugs_per_campaign']:.1f}", sg(v["gap_points"])])
    else:
        same_n += v["drugs_per_campaign"]
        same_p += v["gap_points"]
order3 = list(names.values())
rows.sort(key=lambda r: order3.index(r[0]))
assert abs(same_n - lr["plate4_same_drug_same_action"]) < 0.15         # the same count, rounded separately
rows.append(["Used the same way by both", f"{lr['plate4_same_drug_same_action']:.1f}", sg(same_p)])
rows.append(["All drugs", "384", sg(lr["gap_points"])])
md.append(para(f"Where the {f2(lr['gap_points'])} points of that last-plate gap sit, after RL's 3 plates:"))
md.append(table(["Drug on plate 4", "Drugs per campaign", "Points"], rows, strong=(len(rows) - 1,)))
md.append(para(f"""Positive points favour rule v2; the points and the drug counts add up to the totals, up to rounding. Net of each other's picks, rule v2's
last plate gains {f2(net_rep)} points on second readings, {f2(net_first)} on first tests and {f2(neither)} on drugs
neither planner reads there. Those still move because the estimator refits its model of the cell line on every
reading, so this is an attribution, not a causal split. After rule v2's 3 plates the second readings carry that state's
{f2(lv['gap_points'])}-point gap: {sg(net_rep_v)} net of RL's own second readings
({sg(act(lv, "rule v2 repeat / RL none"))} gross), against {sg(net_first_v)} for first tests, since rule v2 makes few
first tests there ({lv['plate4_rule_v2']['first_tests']:.1f} of 96 wells)."""))
rows8 = []
for grp, lab8 in (("rule v2 repeats, RL does not", "Second reading by rule v2, not RL"),
                  ("RL repeats, rule v2 does not", "Second reading by RL, not rule v2"),
                  ("rule v2 first test, RL none", "First test by rule v2, not RL"),
                  ("RL first test, rule v2 none", "First test by RL, not rule v2")):
    x = t8r[grp]
    rows8.append([lab8, f"{x['drugs_per_campaign']:.1f}", f2(x["plate_noise_sd"]), f2(x["prior_effect"]),
                  f2(x["first_reading_abs_z"]) if "Second" in lab8 else ""])
x = s8["all drugs"]
rows8.append(["All drugs in the library", "384", f2(x["plate_noise_sd"]), f2(x["prior_effect"]), ""])
md.append("What separates those drugs, after RL's 3 plates:")
md.append(table(["Drug on plate 4", "Drugs per campaign", "Plate noise SD", "Effect on other lines",
                 "First reading, noise SDs from that effect"], rows8))
zr, zv = t8r["RL repeats, rule v2 does not"]["first_reading_abs_z"], t8r["rule v2 repeats, RL does not"]["first_reading_abs_z"]
br, bv = t8v["RL repeats, rule v2 does not"], t8v["rule v2 repeats, RL does not"]
md.append(para("""Effect on other lines: the mean, over these drugs, of each drug's median log fold change on the other
cell lines (more negative kills more). The last column applies to second readings only."""))
md.append(para(f"""In all 4 policies, the drugs RL reads a second time instead of rule v2's picks have more plate noise
and stronger effects, and RL's first tests are noisier than rule v2's. After rule v2's 3 plates the second readings
show the same pattern (noise SD {f2(br['plate_noise_sd'])} against {f2(bv['plate_noise_sd'])}; effect
{f2(br['prior_effect'])} against {f2(bv['prior_effect'])}). How far the first reading sat from the drug's usual effect
barely differs ({f2(zr)} against {f2(zv)} noise SDs, and {reversed_z} policy reverses it). This is an association: the score
shows rule v2's picks do better, not why. RL sees 14 inputs per drug, among them its prior, plate noise,
between-line spread and first reading, evidence from drugs with the same mechanism, the line's overall surprise and
the plate number, but not rule v2's computed value of a reading. By that value, RL's last plate is worth
{100 * val["after RL's 3 plates"]["rl_over_rule_v2"]:.0f}% of rule v2's own; that measure comes from rule v2's model,
so it favours rule v2."""))

# 5. The first plate
ov = s3["first_plate_overlap_by_seed"]
md.append("## 5. The first plate: RL is behind early, and little of it carries to the end")
md.append(table(["Wells", "Rule v2", "RL", "Gap", "95% interval"],
                [[str(96 * (p + 1)), pct(V[p]), pct(R[p]), f2(V[p] - R[p]), ci(s10["gap_by_plate"][p]["ci95"])]
                 for p in range(4)]))
md.append(para(f"""After 96 wells RL is {f2(V[0] - R[0])} points behind, its largest gap. Little of that carries to
384 wells: plate 1's part of the final gap is {f2(sh[0]['points'])} points (interval {ci(sh[0]['ci95'])}), and rule
v2 planning only the first plate of RL's campaigns moves the final score by {f2(first['points'])} (interval
{ci(first['ci95'])}). On average {s3['first_plate_overlap_drugs_of_96']:.0f} of the 96 first drugs are the same
({min(ov):.0f} to {max(ov):.0f} by policy), and by 384 wells
{100 * s3['share_of_drugs_with_same_tested_status_at_384']:.0f}% of drugs have the same tested or untested status
under both planners. Most of the early gap
({f2(early_untested)} of {f2(V[0] - R[0])} points)
sits in drugs neither planner has tested yet. Rule v2's first picks have stronger effects on other lines
({f2(f1['prior_effect']['rule_v2_first_plate'])} against {f2(f1['prior_effect']['rl_first_plate'])} for RL, which is
the library average), and in rule v2's model such drugs carry the most information about how sensitive the line is
overall, an estimate that moves the predictions for every untested drug. RL is rewarded only for the final score, so
being behind earlier costs it nothing in training."""))

# 6. Every policy?
md.append("## 6. Every policy, most lines")
md.append(para(f"""Rule v2 planning only the last plate raises each of the 4 policies' scores, by
{pol(last['per_policy'])} points. Across the 80 test lines it helps in {lines_v['RRRR -> RRRV']['lines_better']};
the other way round, RL planning only the last plate of rule v2's campaigns raises the score in
only {lines_r['VVVV -> VVVR']['lines_better']} of the 80. The policy closest to rule v2 (seed {close},
{f2(g['per_policy'][close])} points behind) shows the same pattern: plates 3 and 4 carry
{f2(sh34['per_policy'][close])} points of its gap."""))

# 7. Training
tr_rows = []
for k, lab_ in (("rl 0 episodes", "RL, untrained"), ("rl 64 episodes", "RL, 64"), ("rl 256 episodes", "RL, 256"),
                ("rl 1024 episodes", "RL, 1,024"), ("rl 4096 episodes", "RL, 4,096"), ("rl 16384 episodes", "RL, 16,384"),
                ("rule_v2", "Rule v2"), ("standard_rule", "Fixed baseline: retest beyond 2 noise SDs"),
                ("screen_once", "Never retest")):
    t = s7[k]
    tr_rows.append([lab_] + [f"{x:.0f}" for x in t["repeats_on_plate"][1:]] + [pct(t["error_cut_384"])])
md.append("## 7. What training changed")
md.append(table(["Planner (RL: training episodes)", "Second readings, plate 2", "Plate 3", "Plate 4", "Score"],
                tr_rows, strong=(5, 6)))
md.append(para("""From the scaling run's per-plate results for every saved checkpoint, on the same 240 test
campaigns: wells per campaign, and for RL the mean of the 4 policies. No second reading is possible on plate 1."""))
md.append(para(f"""Training moved RL's second readings later on average ({t0['repeats_on_plate'][1]:.0f} per campaign on
plate 2 untrained, {t16['repeats_on_plate'][1]:.0f} at 16,384; rule v2 makes none there), though not steadily and not
in every policy. On the last plate all 4 trained policies end at {min(p4_16):.0f} to {max(p4_16):.0f} second
readings, against {tv['repeats_on_plate'][3]:.0f} for rule v2. RL was still improving when training stopped: its gap
to rule v2 was {f2(tv['error_cut_384'] - t4k['error_cut_384'])} points at 4,096 episodes and {f2(gap)} at 16,384.
Whether it keeps closing with more training was not tested."""))

# 8. Hypotheses
md.append("## 8. What it suggests (hypotheses for a next run, not results)")
md.append("\n".join([
    "- " + para(f"""The open problem is the endgame: which drugs get the last wells, as second readings or as first
      tests. That is the retest or explore decision itself. RL's last-plate picks differ from rule v2's on about
      {diff_wells:.0f} of 96 wells, and rule v2's score better."""),
    "- " + para("""A next RL run needs no new data: give the policy rule v2's value of each well as an input, so it
      learns corrections to the rule instead of the whole decision, then repeat this split. If that works, the plate
      3 and 4 shares in section 1 should move toward 0. Such a run should be scored on new test lines, since this
      analysis has looked at these 80 in detail."""),
    "- " + para("""For a lab in the loop: in this replay the end of a campaign is where the choice of what to read
      again, or read for the first time, matters most for RL's final gap to rule v2. Acting on that in a real lab
      needs quick re-tests of chosen drugs (cherry-picked plates) and a model that values each well; the replay
      assumes both.""")]))

# How it was checked
h = s4["hybrid_rerun"]
md.append("## How this was checked")
md.append("\n".join([
    "- " + para("""No training and no new data: the scaling run's 4 RL policies at 16,384 training episodes (file
      hashes checked against `scaling/out/frozen_policies.json`) and rule v2, replayed on the scaling run's 240 test
      campaigns (80 lines x 3 campaign seeds)."""),
    "- " + para(f"""Every per-plate error of rule v2 and the 4 policies matches the scaling run's results
      (`scaling/out/results/plates_stage*.csv`): {s2['checked_plates']:,} values, largest difference
      {s2['worst_abs_diff_vs_published']:.0e} in mean squared error (those files keep 8 decimals)."""),
    "- " + para(f"""The swap runs were played again through the benchmark's own code (`scaling.common`): all
      {s4b['kinds']} mixed assignments for all 4 policies on {s4b['campaigns']} campaigns of different lines
      ({s4b['runs']} runs, `step4b_check_all_swaps.py`), and 4 assignments for policies 0 and 2 on {h['campaigns']}
      campaigns ({h['sequences_checked']} runs, `step4_check.py`). Every per-plate error was identical."""),
    "- " + para(f"""Intervals: the scaling run's own rule, as in `scaling/report.py` (4,000 draws resampling the 80
      test lines, each with its 3 campaigns, and the 4 policies). It reproduces the scaling run's interval for the
      gap, {ci(g['ci95'])}."""),
    "- " + para("""Not in the scaling run's frozen plan: designed after its results, on the same 80 test lines;
      the intervals are not adjusted for the many comparisons made here."""),
    "- " + para("""Limits: 1 public screen (PRISM 19Q4, replayed: readings come from 3 replicate plates, nothing is
      measured anew), 1 budget (384 wells in 4 plates), 4 trained policies. The estimator was built together with
      rule v2, so it may favour rule v2. The swap runs are diagnostics, not a new planner.""")]))

doc = "\n\n".join(md) + "\n"
bad = [(i, c) for i, c in enumerate(doc) if ord(c) > 126 or (ord(c) < 32 and c != "\n")]
assert not bad, bad[:5]                                       # ASCII only, so no long dashes
with open(os.path.join(HERE, "RESULTS.md"), "w") as f:
    f.write(doc)
print("written", os.path.join("where_rl_loses", "RESULTS.md"), len(doc), "bytes")
