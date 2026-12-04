"""Evaluate the frozen policies on the evaluation lines with paired campaign seeds.

First checks that the grader, fixed rules, split, policy and evaluation code, and every checkpoint are
byte-identical to when they were frozen. Every policy then plays the same campaigns (line x seed): the
same 384 drugs and the same shuffle of each drug's 3 historical plates into A, B and C. Scores use v0's
grader unchanged. Fixed rules run as published in v0 ("own" estimator), and the fixed baseline and the
never-retest rule also run with rule v2's estimator, so their wells compare with the learned wells on
equal terms.

Usage: python -m rl.evaluate [--out rl/out] [--workers 6] [--smoke]
--smoke plays 2 training lines with seed 99 to test the code path; it never touches an evaluation line.
"""
import argparse, copy, csv, os, sys, time, warnings
warnings.filterwarnings("ignore")
from multiprocessing import Pool

import numpy as np

from pilot.env import Campaign, Data, play
from rl.common import (DATA, EVAL_SEEDS, POOL, ROUNDS, SPLIT, WELLS, ROOT, check_grader, load_json, load_rule,
                       sha256)
from rl.policy import LearnedRule

FIXED = [  # name, rule whose wells are used, estimator
    ("never_retest", "pilot/rule_screen_once.py", "own"),
    ("baseline", "agent_work/rule_baseline.py", "own"),
    ("rule_v2", "agent_work/rule_v2.py", "own"),
    ("never_retest_wells+v2_est", "pilot/rule_screen_once.py", "v2"),
    ("baseline_wells+v2_est", "agent_work/rule_baseline.py", "v2"),
]


class Mix:
    def __init__(self, wells, est):
        self.wells, self.est = wells, est

    def plan(self, st):
        return self.wells.plan(st)

    def predict(self, st):
        return self.est.predict(st)


_W = {}


def _init(checkpoints):
    warnings.filterwarnings("ignore")
    _W["data"] = Data(DATA)
    v2 = load_rule("agent_work/rule_v2.py")
    rules = {}
    for name, rel, est in FIXED:
        r = load_rule(rel)
        rules[name] = r if est == "own" else Mix(r, v2)
    for name, path in checkpoints:
        rules[name] = LearnedRule(os.path.join(ROOT, path), v2)
        rules[name + "_sampled"] = LearnedRule(os.path.join(ROOT, path), v2, sampled=True)
    _W["rules"] = rules


def _campaign(task):
    set_name, line_id, seed = task
    d = _W["data"]
    L = int(np.flatnonzero(d.depmap_id == line_id)[0])
    base = Campaign(d, L, POOL, ROUNDS, WELLS, seed=seed)
    rows = []
    for name, rule in _W["rules"].items():
        c = copy.deepcopy(base)
        if hasattr(rule, "reset"):
            rule.reset(seed, L)
        r = play(c, rule)
        st = c.state
        rows.append([set_name, line_id, str(d.ccle_name[L]), seed, name, f"{r['skill']:.6f}", f"{r['mse']:.6f}", f"{r['mse_prior']:.6f}",
                     sum(len(v) >= 1 for v in st.seen), sum(len(v) == 2 for v in st.seen)])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="rl/out")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    check_grader()
    frozen = load_json(os.path.join(a.out, "frozen_policies.json"))
    bad = [f for f, h in frozen["code_sha256"].items() if sha256(f) != h]
    checkpoints = []
    for seed, eps in sorted(frozen["checkpoints"].items()):
        for ep, c in sorted(eps.items(), key=lambda t: int(t[0])):
            if sha256(c["file"]) != c["sha256"]:
                bad.append(c["file"])
            checkpoints.append((f"learned_s{seed}_ep{int(ep):05d}", c["file"]))
    if bad:
        sys.exit(f"changed since the policies were frozen: {bad}")
    split = load_json(SPLIT)
    if a.smoke:
        tasks = [("smoke_train_lines", n, 99) for n in split["train"][:2]]
        path = os.path.join(a.out, "results", "smoke_eval.csv")
    else:
        tasks = [(s, n, seed) for s in ("new_eval_untouched", "v0_eval_previously_inspected")
                 for n in split[s] for seed in EVAL_SEEDS]
        path = os.path.join(a.out, "results", "eval_campaigns.csv")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    t = time.time()
    with Pool(a.workers, initializer=_init, initargs=(checkpoints,)) as p:
        rows = [r for part in p.imap(_campaign, tasks, chunksize=1) for r in part]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["set", "line", "line_name", "seed", "policy", "skill", "mse", "mse_prior", "drugs_tested", "drugs_repeated"])
        w.writerows(rows)
    print(f"{len(tasks)} campaigns x {len(FIXED) + 2 * len(checkpoints)} policies in {time.time() - t:.0f} s -> {path}")


if __name__ == "__main__":
    main()
