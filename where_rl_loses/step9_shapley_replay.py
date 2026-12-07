"""Step 9: the 8 plate assignments that step 2 did not play (VRVV, VRVR, VRRV, VVRV, RVRR, RVRV, RVVR,
RRVR; V = rule v2 plans that plate, R = RL), for each of the 4 RL policies, on the 240 test campaigns. With step 2's
8 assignments this gives all 16, so each plate's share of the gap can be computed without choosing an order
(Shapley values). Same code path as step 2. Writes out/replay_shapley.npz (not committed) and out/step9_shapley.json.

Usage (from the repo root): .venv/bin/python where_rl_loses/step9_shapley_replay.py [--workers 6] [--limit N]
"""
import argparse, copy, json, os, sys, time, warnings
warnings.filterwarnings("ignore")
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from scaling.common import PLAN, SPLIT, campaign, check_frozen, load_json  # noqa: E402
import step2_replay as s2  # noqa: E402

KINDS = ["VRVV", "VRVR", "VRRV", "VVRV", "RVRR", "RVRV", "RVVR", "RRVR"]
SEQS = [tuple("v2" if c == "V" else f"rl{s}" for c in k) for s in s2.SEEDS for k in KINDS]
NAMES = ["-".join(q) for q in SEQS]
_W = s2._W


def _campaign(task):
    line_id, seed = task
    d, shared, v2 = _W["d"], _W["shared"], _W["v2"]
    L, base = campaign(d, line_id, seed)
    y = base.plates[:, 2]
    pmemo, vmemo = {}, {}

    def predict(st):
        k = s2._key(st)
        if k not in pmemo:
            pmemo[k] = np.asarray(shared.predict(st), dtype=float)
        return pmemo[k]

    def plan(name, st):
        if name == "v2":
            k = s2._key(st)
            if k not in vmemo:
                vmemo[k] = [int(i) for i in v2.plan(st)]
            return vmemo[k]
        return _W["rl"][name].plan(st)

    n = len(base.state.seen)
    mse = np.zeros((len(SEQS), 4))
    reads = np.full((len(SEQS), n, 2), -1, dtype=np.int8)
    for j, seq in enumerate(SEQS):
        c = copy.deepcopy(base)
        st = c.state
        for r in range(4):
            got = c.run_round(plan(seq[r], st))
            assert len(got) == 96
            for i, kind, _ in got:
                reads[j, i, 0 if kind == "new" else 1] = r
            mse[j, r] = float(np.mean((predict(st) - y) ** 2))
    return dict(line=line_id, seed=seed, mse=mse, reads=reads, mse_prior=float(np.mean((base.state.prior - y) ** 2)),
                n_predict=len(pmemo), n_v2plan=len(vmemo))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    plan, split = load_json(PLAN), load_json(SPLIT)
    check_frozen(plan)
    tasks = [(t, s) for t in split["test"] for s in plan["campaign"]["test_campaign_seeds"]]
    if a.limit:
        tasks = tasks[:a.limit]
    t0 = time.time()
    with Pool(a.workers, initializer=s2._init, initargs=(split["train"],)) as p:
        res = []
        for i, r in enumerate(p.imap(_campaign, tasks, chunksize=1)):
            res.append(r)
            if (i + 1) % 20 == 0:
                print(f"{i + 1}/{len(tasks)} campaigns, {time.time() - t0:.0f} s", flush=True)
    z = np.load(os.path.join(HERE, "out", "replay.npz"))
    assert [(str(x), int(y)) for x, y in zip(z["line"][:len(res)], z["seed"][:len(res)])] == \
        [(r["line"], r["seed"]) for r in res]
    assert np.allclose(z["mse_prior"][:len(res)], [r["mse_prior"] for r in res], rtol=0, atol=1e-12)
    np.savez_compressed(os.path.join(HERE, "out", "replay_shapley.npz"), seqs=np.array(NAMES),
                        line=np.array([r["line"] for r in res]), seed=np.array([r["seed"] for r in res]),
                        mse_prior=np.array([r["mse_prior"] for r in res]),
                        mse=np.stack([r["mse"] for r in res]), reads=np.stack([r["reads"] for r in res]))
    mse = np.stack([r["mse"] for r in res])
    D = sum(r["mse_prior"] for r in res)
    cut = {k: round(100 * (1 - float(np.mean([mse[:, NAMES.index("-".join("v2" if c == "V" else f"rl{s}" for c in k)), 3].sum()
                                                for s in s2.SEEDS])) / D), 6) for k in KINDS}
    out = dict(campaigns=len(res), kinds=KINDS, wall_seconds=round(time.time() - t0),
               predict_calls=int(sum(r["n_predict"] for r in res)), v2_plan_calls=int(sum(r["n_v2plan"] for r in res)),
               error_cut_384_by_kind=cut)
    json.dump(out, open(os.path.join(HERE, "out", "step9_shapley.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
