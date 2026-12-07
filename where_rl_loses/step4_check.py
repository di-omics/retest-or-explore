"""Step 4: independent checks of steps 2 and 3, by other code paths.

1. The pure planners' error cut by plate, recomputed straight from the published CSVs, must equal the replay's.
2. 12 campaigns (one every 20th, so 12 different lines) are replayed again with the benchmark's own objects
   (scaling.common's learned_planner, scripted_planners and play_rounds) and a planner that switches after k plates;
   every per-plate error must equal the replay's for the same sequence.
3. Bookkeeping: each plate holds 96 wells, a second reading always comes after the first, and the gap split by
   drug status adds up to the whole gap after every plate.
Writes out/step4_check.json.
"""
import copy, csv, json, os, sys, warnings
warnings.filterwarnings("ignore")
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

from scaling.common import (PLAN, SPLIT, Planned, campaign, learned_planner, load_json, load_rule,  # noqa: E402
                            play_rounds, pool_data, scripted_planners)

# 2. Hybrids through the benchmark's own objects ------------------------------------------------------------------


class Switch:
    def __init__(self, first, rest, k):
        self.first, self.rest, self.k = first, rest, k

    def plan(self, st):
        return (self.first if st.round < self.k else self.rest).plan(st)


_W = {}


def _init(train):
    warnings.filterwarnings("ignore")
    _W["d"] = pool_data(train)
    shared = load_rule("agent_work/rule_v2.py")
    _W["shared"] = shared
    _W["v2"] = dict(scripted_planners(shared))["rule_v2"]
    _W["rl"] = {s: learned_planner(os.path.join(REPO, f"scaling/out/runs/seed{s}/ep16384.npz"), shared)
                for s in (0, 2)}


def _one(task):
    ci, line_id, seed = task
    L, base = campaign(_W["d"], line_id, seed)
    out = []
    for s in (0, 2):
        r, v = _W["rl"][s], _W["v2"]
        for name, first, rest, k in ((f"v2-rl{s}-rl{s}-rl{s}", v, r, 1), (f"rl{s}-v2-v2-v2", r, v, 1),
                                     (f"v2-v2-rl{s}-rl{s}", v, r, 2), (f"rl{s}-rl{s}-rl{s}-v2", r, v, 3)):
            c = copy.deepcopy(base)
            got = play_rounds(c, Planned(Switch(first, rest, k), _W["shared"].predict))
            out.append((ci, name, [g["mse"] for g in got]))
    return out


if __name__ == "__main__":
    z = np.load(os.path.join(HERE, "out", "replay.npz"))
    seqs = [str(s) for s in z["seqs"]]
    res = {}

    # 1. Published CSVs -------------------------------------------------------------------------------------------
    rows = []
    for stage in (1, 2):
        with open(os.path.join(REPO, f"scaling/out/results/plates_stage{stage}.csv")) as f:
            rows += list(csv.DictReader(f))


    def pub_cut(planner, episodes):
        out = []
        for p in range(1, 5):
            sel = [r for r in rows if r["planner"] == planner and r["train_episodes"] == episodes and int(r["plate"]) == p]
            n_seeds = len({r["policy_seed"] for r in sel})
            num = sum(float(r["mse"]) for r in sel) / n_seeds
            den = sum(float(r["mse_prior"]) for r in sel) / n_seeds
            out.append(100 * (1 - num / den))
        return out


    D = float(z["mse_prior"].sum())
    mse = z["mse"]
    mine_v = [100 * (1 - mse[:, seqs.index("v2-v2-v2-v2"), p].sum() / D) for p in range(4)]
    mine_r = [100 * (1 - np.mean([mse[:, seqs.index(f"rl{s}-rl{s}-rl{s}-rl{s}"), p].sum() for s in range(4)]) / D)
              for p in range(4)]
    pv, pr = pub_cut("rule_v2", ""), pub_cut("rl", "16384")
    res["csv_vs_replay_max_abs_diff_points"] = float(max(np.abs(np.subtract(pv, mine_v)).max(),
                                                         np.abs(np.subtract(pr, mine_r)).max()))
    res["published_cut_rule_v2"] = [round(x, 3) for x in pv]
    res["published_cut_rl"] = [round(x, 3) for x in pr]
    assert res["csv_vs_replay_max_abs_diff_points"] < 1e-6

    split, plan = load_json(SPLIT), load_json(PLAN)
    tasks = [(t, s) for t in split["test"] for s in plan["campaign"]["test_campaign_seeds"]]
    pick = list(range(0, len(tasks), 20))
    assert [tuple(tasks[i]) for i in pick] == [(str(z["line"][i]), int(z["seed"][i])) for i in pick]
    with Pool(6, initializer=_init, initargs=(split["train"],)) as p:
        got = [x for part in p.map(_one, [(i, *tasks[i]) for i in pick]) for x in part]
    worst = max(abs(m - mse[ci, seqs.index(name), p]) for ci, name, ms in got for p, m in enumerate(ms))
    res["hybrid_rerun"] = dict(campaigns=len(pick), sequences_checked=len(got), max_abs_diff_mse=float(worst))
    assert worst < 1e-12, worst

    # 3. Bookkeeping ----------------------------------------------------------------------------------------------
    reads = z["reads"]
    per_plate = np.stack([((reads[..., 0] == p) | (reads[..., 1] == p)).sum(-1) for p in range(4)], -1)
    assert (per_plate == 96).all()
    both = (reads[..., 1] >= 0)
    assert (reads[..., 0][both] < reads[..., 1][both]).all() and (reads[..., 0][both] >= 0).all()
    d3 = load_json(os.path.join(HERE, "out", "step3_decompose.json"))
    s2 = load_json(os.path.join(HERE, "out", "step2_replay.json"))
    sums = []
    for p, (label, tab) in enumerate(d3["gap_by_drug_status"].items()):
        total = s2["error_cut_by_kind"]["VVVV"][p] - s2["error_cut_by_kind"]["RRRR"][p]
        sums.append((label, round(sum(v["gap_points"] for v in tab.values()), 3), round(total, 3)))
        assert abs(sum(v["gap_points"] for v in tab.values()) - total) < 2e-3, (label, total)
    res["gap_split_adds_up"] = sums
    res["wells_per_plate_all_96"] = True
    with open(os.path.join(HERE, "out", "step4_check.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))
