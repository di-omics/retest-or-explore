"""Evaluate the frozen policies on the evaluation lines with paired campaign seeds.

First checks that the grader, fixed rules, split, policy and evaluation code, and every checkpoint are
byte-identical to when they were frozen.

Two controls:
1. Primary comparison ("shared_estimator"): every planner's wells go through ONE frozen prediction function,
   rule v2's estimator (agent_work/rule_v2.py predict, unchanged, hash in rl/frozen/grader.json): never retest,
   the fixed baseline, rule v2's planner and every learned checkpoint. v0 let each rule change both its wells
   and its predictions; here only the wells differ. The old end-to-end scores (each rule's own predictions,
   as v0 scored them) are logged separately ("end_to_end").
2. Training-only reference pool: drug eligibility, plate noise and priors for every evaluation campaign come
   from the 295 training lines only (rl.common.PoolData), so no evaluation line enters any campaign's library,
   noise or priors. Training used the same pool (leave-one-out).
Every policy plays the same campaigns (line x campaign seed): same drugs, same shuffle of each drug's 3
historical plates into A, B and C, scored by v0's grader unchanged. A separate check replays v0's end-to-end
rules with v0's full pool on v0's lines, to confirm the harness reproduces v0's published scores.

Usage: python -m rl.evaluate [--out rl/out] [--workers 6] [--smoke]
--smoke plays 2 training lines with seed 99 to test the code path; it never touches an evaluation line.
"""
import argparse, copy, csv, os, sys, time, warnings
warnings.filterwarnings("ignore")
from multiprocessing import Pool

import numpy as np

from pilot.env import Campaign, Data, play
from rl.common import (DATA, EVAL_SEEDS, POOL, ROOT, ROUNDS, SPLIT, WELLS, PoolData, check_grader, load_json,
                       load_rule, sha256)
from rl.policy import LearnedRule

SHARED_ESTIMATOR = "agent_work/rule_v2.py"    # the one frozen prediction function of the primary comparison
PLANNERS = [("never_retest", "pilot/rule_screen_once.py"), ("fixed", "agent_work/rule_baseline.py"),
            ("v2", "agent_work/rule_v2.py")]
# Old end-to-end rules, each with its own predictions. Rule v2's own estimator is the shared one, so its
# end-to-end score equals its shared_estimator score on the same campaigns and is not replayed twice.
END_TO_END = [("never_retest", "pilot/rule_screen_once.py", "v0_shrinkage"),
              ("fixed", "agent_work/rule_baseline.py", "v0_shrinkage"),
              ("reference", "pilot/ref_rule.py", "moa_pooled")]
V0_CHECK = [("never_retest", "pilot/rule_screen_once.py", "v0_shrinkage"),
            ("fixed", "agent_work/rule_baseline.py", "v0_shrinkage"),
            ("v2", "agent_work/rule_v2.py", "rule_v2")]
COLUMNS = ["set", "pool", "line", "line_name", "campaign_seed", "comparison", "planner", "estimator", "policy_seed",
           "train_episodes", "mode", "skill", "mse", "mse_prior", "drugs_tested", "drugs_repeated"]


class Planned:
    """Wells from one rule, predictions from one function."""

    def __init__(self, planner, predict):
        self.planner, self.predict_fn = planner, predict

    def plan(self, st):
        return self.planner.plan(st)

    def predict(self, st):
        return self.predict_fn(st)


_W = {}


def _init(checkpoints, train_ids):
    warnings.filterwarnings("ignore")
    full = Data(DATA)
    _W["data"] = {"training_only": PoolData(full, train_ids), "v0_full": full}
    shared = load_rule(SHARED_ESTIMATOR)
    predict = shared.predict                   # one function object for every planner below
    pol = []
    for name, rel in PLANNERS:
        pol.append((("shared_estimator", name, "rule_v2", "", "", ""), Planned(load_rule(rel), predict)))
    for seed, ep, path in checkpoints:
        for mode in ("deterministic", "sampled"):
            r = LearnedRule(os.path.join(ROOT, path), shared, sampled=(mode == "sampled"))
            pol.append((("shared_estimator", "learned", "rule_v2", seed, ep, mode), Planned(r, predict)))
    for name, rel, est in END_TO_END:
        pol.append((("end_to_end", name, est, "", "", ""), load_rule(rel)))
    _W["primary"] = pol
    _W["v0_check"] = [(("end_to_end", name, est, "", "", ""), load_rule(rel)) for name, rel, est in V0_CHECK]


def _campaign(task):
    set_name, pool, line_id, seed = task
    d = _W["data"][pool]
    L = int(np.flatnonzero(d.depmap_id == line_id)[0])
    base = Campaign(d, L, POOL, ROUNDS, WELLS, seed=seed)
    rows = []
    for key, rule in (_W["v0_check"] if pool == "v0_full" else _W["primary"]):
        c = copy.deepcopy(base)
        inner = getattr(rule, "planner", rule)
        if hasattr(inner, "reset"):
            inner.reset(seed, L)
        r = play(c, rule)
        st = c.state
        rows.append([set_name, pool, line_id, str(d.ccle_name[L]), seed, *key, f"{r['skill']:.6f}", f"{r['mse']:.6f}",
                     f"{r['mse_prior']:.6f}", sum(len(v) >= 1 for v in st.seen), sum(len(v) == 2 for v in st.seen)])
        assert rows[-1][-1] + rows[-1][-2] == ROUNDS * WELLS     # every policy spends the full well budget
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
            checkpoints.append((seed, ep, c["file"]))
    if bad:
        sys.exit(f"changed since the policies were frozen: {bad}")
    split = load_json(SPLIT)
    if a.smoke:
        tasks = [("smoke_train_lines", pool, n, 99) for n in split["train"][:2] for pool in ("training_only", "v0_full")]
        path = os.path.join(a.out, "results", "smoke_eval.csv")
    else:
        tasks = [(s, "training_only", n, seed) for s in ("new_eval_untouched", "v0_eval_previously_inspected")
                 for n in split[s] for seed in EVAL_SEEDS]
        tasks += [("v0_eval_previously_inspected", "v0_full", n, seed)
                  for n in split["v0_eval_previously_inspected"] for seed in EVAL_SEEDS]
        path = os.path.join(a.out, "results", "eval_campaigns.csv")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    t = time.time()
    with Pool(a.workers, initializer=_init, initargs=(checkpoints, split["train"])) as p:
        rows = [r for part in p.imap(_campaign, tasks, chunksize=1) for r in part]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        w.writerows(rows)
    print(f"{len(tasks)} campaigns, {len(rows)} policy plays in {time.time() - t:.0f} s -> {path}")


if __name__ == "__main__":
    main()
