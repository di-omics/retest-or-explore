"""Play the frozen benchmark on the test lines, plate by plate.

First checks that the split, plan, data, grader, rules and training code are byte-identical to the freeze
(scaling/frozen/plan.json), and that the evaluation code and every checkpoint of the stage match
scaling/out/frozen_policies.json. Every planner plays the same campaigns (test line x campaign seeds 11, 12,
13): the same 384 drugs and the same shuffle of each drug's 3 historical plates into A (first test), B (repeat)
and C (held out). After each plate the shared estimator predicts all 384 drugs and the prediction is scored
on plate C. Within one campaign, identical readings give identical predictions (rule v2's predict is a pure
function of the campaign state), so predictions are reused across planners whose readings coincide.

Usage: python -m scaling.evaluate --stage 1 [--workers 6] [--out scaling/out]
       python -m scaling.evaluate --smoke    2 training lines, campaign seed 99, the stage-1 checkpoints or
                                             ep0; checks plate-4 scores equal pilot/env.py's play() exactly.
                                             Never touches a test line.
Writes scaling/out/results/plates_stage{N}.csv (or smoke_plates.csv): one row per planner x campaign x plate.
"""
import argparse, copy, csv, glob, os, sys, time, warnings
warnings.filterwarnings("ignore")
from multiprocessing import Pool

import numpy as np

from pilot.env import play
from scaling.common import (PLAN, ROUNDS, SHARED_ESTIMATOR, SPLIT, WELLS, campaign, check_frozen, learned_planner,
                            load_json, load_rule, play_rounds, pool_data, scripted_planners, sha256)
from scaling.freeze_policies import EVAL_CODE

COLUMNS = ["line", "line_name", "campaign_seed", "planner", "policy_seed", "train_episodes", "plate", "wells",
           "drugs_tested", "drugs_repeated", "mse", "mse_prior"]


class Memo:
    """rule v2's predict, remembered per campaign state (round + every reading so far)."""

    def __init__(self, f):
        self.f, self.d, self.calls = f, {}, 0

    def __call__(self, st):
        self.calls += 1
        key = (st.round, tuple(tuple(v) for v in st.seen))
        if key not in self.d:
            self.d[key] = self.f(st)
        return self.d[key]


_W = {}


def _init(train, checkpoints, with_scripted, smoke):
    warnings.filterwarnings("ignore")
    _W["d"] = pool_data(train)
    shared = load_rule(SHARED_ESTIMATOR)
    _W["shared"] = shared
    pl = []
    if with_scripted:
        pl += [((name, "", ""), p) for name, p in scripted_planners(shared)]
    for seed, ep, path in checkpoints:
        pl.append((("rl", seed, ep), learned_planner(path, shared)))
    _W["planners"], _W["smoke"] = pl, smoke


def _campaign(task):
    line_id, seed = task
    L, base = campaign(_W["d"], line_id, seed)
    memo = Memo(_W["shared"].predict)
    rows = []
    for key, p in _W["planners"]:
        c = copy.deepcopy(base)
        p.reset(seed, L)
        p.predict = memo
        res = play_rounds(c, p)
        assert res[-1]["wells"] == ROUNDS * WELLS and res[-1]["tested"] + res[-1]["repeated"] == ROUNDS * WELLS
        if _W["smoke"]:              # plate 4 must equal pilot/env.py's own play() with the same planner
            c2 = copy.deepcopy(base)
            p.reset(seed, L)
            p.predict = _W["shared"].predict
            r2 = play(c2, p)
            assert (r2["mse"], r2["mse_prior"]) == (res[-1]["mse"], res[-1]["mse_prior"]), key
        for r in res:
            rows.append([line_id, str(_W["d"].ccle_name[L]), seed, *key, r["plate"], r["wells"], r["tested"],
                         r["repeated"], f"{r['mse']:.8f}", f"{r['mse_prior']:.8f}"])
    return rows, memo.calls, len(memo.d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default="scaling/out")
    a = ap.parse_args()
    plan, split = load_json(PLAN), load_json(SPLIT)
    check_frozen(plan)
    if sha256(SPLIT) != plan["split_sha256"]:
        sys.exit("split changed since the benchmark was frozen")
    fp = os.path.join(a.out, "frozen_policies.json")
    if a.smoke:
        stages = load_json(fp)["stages"] if os.path.exists(fp) else []
        ckpts = [(c["seed"], c["episodes"], c["file"]) for c in stages[0]["checkpoints"]] if stages else \
            [(int(f.split("seed")[1].split("/")[0]), 0, f) for f in sorted(glob.glob(os.path.join(a.out, "runs", "seed*", "ep00000.npz")))]
        tasks = [(t, 99) for t in split["train"][:2]]
        with_scripted, path = True, os.path.join(a.out, "results", "smoke_plates.csv")
    else:
        stages = load_json(fp)["stages"]
        st = stages[a.stage - 1]
        bad = [f for f, h in st["code_sha256"].items() if sha256(f) != h]
        bad += [c["file"] for c in st["checkpoints"] if sha256(c["file"]) != c["sha256"]]
        if bad or {f: sha256(f) for f in EVAL_CODE} != st["code_sha256"]:
            sys.exit(f"changed since stage {a.stage} was frozen: {bad}")
        ckpts = [(c["seed"], c["episodes"], c["file"]) for c in st["checkpoints"]]
        tasks = [(t, s) for t in split["test"] for s in plan["campaign"]["test_campaign_seeds"]]
        with_scripted, path = a.stage == 1, os.path.join(a.out, "results", f"plates_stage{a.stage}.csv")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    t = time.time()
    rows, calls, unique = [], 0, 0
    with Pool(a.workers, initializer=_init, initargs=(split["train"], ckpts, with_scripted, a.smoke)) as p:
        for part, c, u in p.imap_unordered(_campaign, tasks, chunksize=1):
            rows += part
            calls, unique = calls + c, unique + u
    rows.sort(key=lambda r: (r[0], r[2], r[3], str(r[4]), str(r[5]), r[6]))
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        w.writerows(rows)
    print(f"{len(tasks)} campaigns x {len(rows) // max(len(tasks), 1) // ROUNDS} planners x {ROUNDS} plates in "
          f"{time.time() - t:.0f} s ({unique} of {calls} estimator calls computed, the rest reused) -> {path}")


if __name__ == "__main__":
    main()
