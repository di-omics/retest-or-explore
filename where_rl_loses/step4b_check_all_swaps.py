"""Step 4b: every swap assignment (all 14 mixed ones of the 16, so step 2's and step 9's) for all 4 RL policies,
played again through the benchmark's own objects (scaling.common's learned_planner, scripted_planners, Planned and
play_rounds, a fresh campaign per run, no memo) on 6 campaigns (every 40th, so 6 different lines). Every per-plate
error must equal the replay's. Writes out/step4b_check.json."""
import itertools, json, os, sys, warnings
warnings.filterwarnings("ignore")
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

from scaling.common import (PLAN, SPLIT, Planned, campaign, learned_planner, load_json, load_rule,  # noqa: E402
                            play_rounds, pool_data, scripted_planners)

KINDS = ["".join(k) for k in itertools.product("VR", repeat=4) if len(set(k)) == 2]
_W = {}


class ByPlate:
    def __init__(self, planners):
        self.planners = planners

    def plan(self, st):
        return self.planners[st.round].plan(st)


def _init(train):
    warnings.filterwarnings("ignore")
    _W["d"] = pool_data(train)
    shared = load_rule("agent_work/rule_v2.py")
    _W["shared"] = shared
    _W["v2"] = dict(scripted_planners(shared))["rule_v2"]
    _W["rl"] = {s: learned_planner(os.path.join(REPO, f"scaling/out/runs/seed{s}/ep16384.npz"), shared) for s in range(4)}


def _one(task):
    ci, line_id, seed = task
    out = []
    for s in range(4):
        for k in KINDS:
            _, c = campaign(_W["d"], line_id, seed)              # a fresh campaign for every run
            pl = [_W["v2"] if ch == "V" else _W["rl"][s] for ch in k]
            got = play_rounds(c, Planned(ByPlate(pl), _W["shared"].predict))
            out.append((ci, "-".join("v2" if ch == "V" else f"rl{s}" for ch in k), [g["mse"] for g in got]))
    return out


if __name__ == "__main__":
    z = np.load(os.path.join(HERE, "out", "replay.npz"))
    y = np.load(os.path.join(HERE, "out", "replay_shapley.npz"))
    names = [str(a) for a in z["seqs"]] + [str(a) for a in y["seqs"]]
    mse = np.concatenate([z["mse"], y["mse"]], axis=1)
    split, plan = load_json(SPLIT), load_json(PLAN)
    tasks = [(t, s) for t in split["test"] for s in plan["campaign"]["test_campaign_seeds"]]
    pick = list(range(0, len(tasks), 40))
    with Pool(6, initializer=_init, initargs=(split["train"],)) as p:
        got = [x for part in p.map(_one, [(i, *tasks[i]) for i in pick]) for x in part]
    worst = max(abs(m - mse[ci, names.index(nm), p]) for ci, nm, ms in got for p, m in enumerate(ms))
    res = dict(campaigns=len(pick), kinds=len(KINDS), policies=4, runs=len(got), max_abs_diff_mse=float(worst))
    assert worst < 1e-12, worst
    json.dump(res, open(os.path.join(HERE, "out", "step4b_check.json"), "w"), indent=1)
    print(json.dumps(res))
