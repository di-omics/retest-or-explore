"""Step 2: replay rule v2 and the 4 RL policies at 16,384 episodes on the 240 test campaigns, deterministically
(no training, no sampling), and the hybrids that switch from one planner to the other after k plates.

Every planner plays the published campaigns (80 test lines x campaign seeds 11, 12, 13) with the published code:
scaling/common.py's campaign(), the frozen checkpoints (sha256 checked against scaling/out/frozen_policies.json),
rule v2's plan, and rule v2's predict as the one estimator. The per-plate error of every pure planner is checked
against the published plates_stage1.csv (rule v2) and plates_stage2.csv (RL at 16,384 episodes).

Usage (from the repo root): .venv/bin/python where_rl_loses/step2_replay.py [--workers 6] [--limit N]
Writes out/replay.npz (not committed) and out/step2_replay.json.
"""
import argparse, copy, csv, json, os, sys, time, warnings
warnings.filterwarnings("ignore")
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

from scaling.common import PLAN, SPLIT, campaign, check_frozen, load_json, load_rule, pool_data, sha256  # noqa: E402
from rl.policy import MLPPolicy, features  # noqa: E402

EPISODES = 16384
SEEDS = (0, 1, 2, 3)
# A sequence names the planner of each of the 4 plates: "v2" = rule v2's plan, "rlS" = RL seed S, deterministic.
SEQS = [("v2",) * 4]
for s in SEEDS:
    r = f"rl{s}"
    SEQS.append((r,) * 4)
    for k in (1, 2, 3):
        SEQS.append(("v2",) * k + (r,) * (4 - k))     # rule v2 for the first k plates, then RL
        SEQS.append((r,) * k + ("v2",) * (4 - k))     # RL for the first k plates, then rule v2
NAMES = ["-".join(s) for s in SEQS]

_W = {}


def _init(train):
    warnings.filterwarnings("ignore")
    _W["d"] = pool_data(train)
    _W["shared"] = load_rule("agent_work/rule_v2.py")      # the shared estimator (rule v2's predict)
    _W["v2"] = load_rule("agent_work/rule_v2.py")          # rule v2's planner, loaded separately as in the benchmark
    _W["rl"] = {f"rl{s}": MLPPolicy.load(os.path.join(REPO, f"scaling/out/runs/seed{s}/ep{EPISODES}.npz"))
                for s in SEEDS}


def _key(st):
    return (st.round, tuple(tuple(v) for v in st.seen))


def _campaign(task):
    line_id, seed = task
    d, shared, v2 = _W["d"], _W["shared"], _W["v2"]
    L, base = campaign(d, line_id, seed)
    st0 = base.state
    n = len(st0.seen)
    y = base.plates[:, 2]
    pmemo, vmemo = {}, {}

    def predict(st):
        k = _key(st)
        if k not in pmemo:
            pmemo[k] = np.asarray(shared.predict(st), dtype=float)
        return pmemo[k]

    def plan(name, st):
        if name == "v2":
            k = _key(st)
            if k not in vmemo:
                vmemo[k] = [int(i) for i in v2.plan(st)]
            return vmemo[k]
        return _W["rl"][name].plan(st)

    # What each planner sees before the first plate.
    prior, att, k, ybar, m, V, v, vb = v2._line(st0)
    Vv = V + vb
    voi0 = v2._voi(m, Vv, np.zeros(n), v, k, ybar)
    g20 = v2._g2(Vv, v)
    cand, X = features(st0)
    assert np.array_equal(cand, np.arange(n))
    rl_score0 = np.stack([_W["rl"][f"rl{s}"].forward(X)[0] for s in SEEDS])

    mse = np.zeros((len(SEQS), 4))
    reads = np.full((len(SEQS), n, 2), -1, dtype=np.int8)       # plate of the first and second reading, -1 = none
    rank = np.full((len(SEQS), n, 2), -1, dtype=np.int16)        # position of that well within its plate
    se_final = np.zeros((len(SEQS), n), dtype=np.float32)
    pure = [j for j, s in enumerate(SEQS) if len(set(s)) == 1]
    preds = np.zeros((len(pure), 4, n), dtype=np.float32)
    for j, seq in enumerate(SEQS):
        c = copy.deepcopy(base)
        st = c.state
        for r in range(4):
            got = c.run_round(plan(seq[r], st))
            assert len(got) == 96
            for pos, (i, kind, _) in enumerate(got):
                slot = 0 if kind == "new" else 1
                reads[j, i, slot], rank[j, i, slot] = r, pos
            p = predict(st)
            mse[j, r] = float(np.mean((p - y) ** 2))
            if j in pure:
                preds[pure.index(j), r] = p
        se_final[j] = (p - y) ** 2
    return dict(line=line_id, line_name=str(d.ccle_name[L]), tissue=str(d.tissue[L]), seed=seed,
                pool=base.pool.astype(np.int32), plates=base.plates.astype(np.float32),
                prior=np.asarray(st0.prior, dtype=np.float32), line_sd=np.asarray(st0.line_sd, dtype=np.float32),
                plate_sd=np.asarray(st0.plate_sd, dtype=np.float32), tau2=np.asarray(st0.tau2(), dtype=np.float32),
                v2_m0=m.astype(np.float32), v2_V0=Vv.astype(np.float32), v2_v0=v.astype(np.float32),
                v2_voi0=voi0.astype(np.float32), v2_g20=g20.astype(np.float32), rl_score0=rl_score0.astype(np.float32),
                mse=mse, mse_prior=float(np.mean((st0.prior - y) ** 2)), reads=reads, rank=rank,
                se_final=se_final, preds=preds, n_predict=len(pmemo), n_v2plan=len(vmemo))


def _published():
    """(line, campaign_seed, planner key) -> 4 published mse values."""
    out = {}
    for stage in (1, 2):
        with open(os.path.join(REPO, f"scaling/out/results/plates_stage{stage}.csv")) as f:
            for row in csv.DictReader(f):
                if row["planner"] == "rule_v2":
                    key = "v2"
                elif row["planner"] == "rl" and row["train_episodes"] == str(EPISODES):
                    key = f"rl{row['policy_seed']}"
                else:
                    continue
                out.setdefault((row["line"], int(row["campaign_seed"]), key), {})[int(row["plate"])] = \
                    (float(row["mse"]), float(row["mse_prior"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    plan, split = load_json(PLAN), load_json(SPLIT)
    check_frozen(plan)
    if sha256(SPLIT) != plan["split_sha256"]:
        sys.exit("split changed since the benchmark was frozen")
    st2 = load_json(os.path.join(REPO, "scaling/out/frozen_policies.json"))["stages"][1]
    for c in st2["checkpoints"]:
        if c["episodes"] == EPISODES:
            assert sha256(c["file"]) == c["sha256"], c["file"]
    tasks = [(t, s) for t in split["test"] for s in plan["campaign"]["test_campaign_seeds"]]
    if a.limit:
        tasks = tasks[:a.limit]
    t0 = time.time()
    with Pool(a.workers, initializer=_init, initargs=(split["train"],)) as p:
        res = []
        for i, r in enumerate(p.imap(_campaign, tasks, chunksize=1)):
            res.append(r)
            if (i + 1) % 20 == 0:
                print(f"{i + 1}/{len(tasks)} campaigns, {time.time() - t0:.0f} s", flush=True)
    wall = time.time() - t0

    # Check every pure planner against the published per-plate errors.
    pub = _published()
    worst, checked = 0.0, 0
    for r in res:
        for j, seq in enumerate(SEQS):
            if len(set(seq)) != 1:
                continue
            ref = pub[(r["line"], r["seed"], seq[0])]
            for plate in range(4):
                m_pub, mp_pub = ref[plate + 1]
                worst = max(worst, abs(r["mse"][j, plate] - m_pub), abs(r["mse_prior"] - mp_pub))
                checked += 1
    assert worst < 1e-7, worst

    keys = ["pool", "plates", "prior", "line_sd", "plate_sd", "tau2", "v2_m0", "v2_V0", "v2_v0", "v2_voi0", "v2_g20",
            "rl_score0", "mse", "reads", "rank", "se_final", "preds"]
    np.savez_compressed(os.path.join(HERE, "out", "replay.npz"), seqs=np.array(NAMES),
                        line=np.array([r["line"] for r in res]), line_name=np.array([r["line_name"] for r in res]),
                        tissue=np.array([r["tissue"] for r in res]), seed=np.array([r["seed"] for r in res]),
                        mse_prior=np.array([r["mse_prior"] for r in res]),
                        **{k: np.stack([r[k] for r in res]) for k in keys})

    # Pooled error cut per plate for each kind of sequence (RL kinds averaged over the 4 seeds).
    mse = np.stack([r["mse"] for r in res])                  # (campaigns, seqs, plates)
    mp = np.array([r["mse_prior"] for r in res]).sum()
    kinds = {}
    for j, seq in enumerate(SEQS):
        kind = "".join("V" if x == "v2" else "R" for x in seq)
        kinds.setdefault(kind, []).append(j)
    cut = {kind: [round(100 * (1 - float(np.mean([mse[:, j, p].sum() for j in js])) / mp), 4) for p in range(4)]
           for kind, js in kinds.items()}
    per_seed = {"-".join(SEQS[j]): [round(100 * (1 - mse[:, j, p].sum() / mp), 4) for p in range(4)]
                for j in range(len(SEQS))}
    out = dict(campaigns=len(res), sequences=NAMES, checked_plates=checked, worst_abs_diff_vs_published=worst,
               wall_seconds=round(wall), predict_calls=int(sum(r["n_predict"] for r in res)),
               v2_plan_calls=int(sum(r["n_v2plan"] for r in res)),
               error_cut_by_kind=cut, error_cut_by_sequence=per_seed)
    with open(os.path.join(HERE, "out", "step2_replay.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(dict(cut=cut, worst=worst, checked=checked, wall=round(wall)), indent=1))


if __name__ == "__main__":
    main()
