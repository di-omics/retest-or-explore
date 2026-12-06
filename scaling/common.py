"""Shared pieces of the scaling benchmark: the frozen split and plan, training-only priors, the planners, and
round-by-round play in which every planner's wells go through one shared estimator."""
import hashlib, os

import numpy as np

from pilot.env import Campaign, Data
from rl.common import (DATA, POOL, ROOT, ROUNDS, WELLS, PoolData, SubsetData, _prior_chunk, eligible,
                       line_index, load_json, load_rule, sha256)
from rl.policy import LearnedRule

HERE = os.path.join(ROOT, "scaling")
FROZEN = os.path.join(HERE, "frozen")
SPLIT = os.path.join(FROZEN, "split.json")
PLAN = os.path.join(FROZEN, "plan.json")

SHARED_ESTIMATOR = "agent_work/rule_v2.py"     # rule v2's predict, unchanged: the one prediction function
SCRIPTED = [                                   # (name in the results, file, what it is)
    ("screen_once", "pilot/rule_screen_once.py",
     "fixed sampling: test each drug once in library order, never repeat"),
    ("standard_rule", "agent_work/rule_baseline.py",
     "repeat any first reading more than 2 plate-noise SDs from its prior, then test new drugs in library order"),
    ("rule_v2", "agent_work/rule_v2.py",
     "rule v2's planner (value of information), the strongest scripted planner so far"),
]
# Every file that defines the campaigns, the planners or the training; hashed when the benchmark is frozen.
FROZEN_CODE = ["pilot/env.py", "agent_work/rule_v2.py", "agent_work/rule_baseline.py", "pilot/rule_screen_once.py",
               "rl/policy.py", "rl/train.py", "rl/common.py", "scaling/common.py", "scaling/freeze.py",
               "scaling/train.py"]


class Planned:
    """Wells from one planner, predictions from the shared estimator."""

    def __init__(self, planner, predict):
        self.planner, self.predict = planner, predict

    def reset(self, campaign_seed, line):
        if hasattr(self.planner, "reset"):
            self.planner.reset(campaign_seed, line)

    def plan(self, st):
        return self.planner.plan(st)


def scripted_planners(shared):
    return [(name, Planned(load_rule(rel), shared.predict)) for name, rel, _ in SCRIPTED]


def learned_planner(path, shared):
    """A frozen checkpoint, deterministic (the top-scoring wells of each plate), as deployed."""
    return Planned(LearnedRule(path, shared, sampled=False), shared.predict)


def play_rounds(c, planner):
    """Play every plate with planner.plan; after each plate, predict all 384 drugs with the shared estimator
    and score against held-out plate C. Planning never sees these predictions. Every reading, first test or
    repeat, takes one well of the budget."""
    st, y = c.state, c.plates[:, 2]
    mse_prior = float(np.mean((st.prior - y) ** 2))
    out = []
    while st.round < st.rounds:
        c.run_round(planner.plan(st))
        pred = np.asarray(planner.predict(st), dtype=float)
        if pred.shape != y.shape or not np.all(np.isfinite(pred)):
            raise ValueError("predictions must be finite, one per drug")
        out.append(dict(plate=st.round, wells=sum(len(v) for v in st.seen), mse=float(np.mean((pred - y) ** 2)),
                        mse_prior=mse_prior, tested=sum(len(v) >= 1 for v in st.seen),
                        repeated=sum(len(v) == 2 for v in st.seen)))
    return out


def campaign(d, line_id, seed):
    L = int(np.flatnonzero(d.depmap_id == line_id)[0])
    return L, Campaign(d, L, POOL, ROUNDS, WELLS, seed=seed)


def train_data(full, ids, workers=6):
    """SubsetData over the training lines with leave-one-out priors (pilot/env.py's formula, other training
    lines only). Cached in data/ (not committed) under a name keyed by the lines; the pilot's own cache is
    read when it holds the same lines, and never written."""
    lines = line_index(full, ids)
    key = hashlib.sha256(",".join(ids).encode()).hexdigest()
    keys = ("prior", "line_sd", "plate_sd", "q05")
    own = os.path.join(ROOT, "data", f"train_priors_{key[:16]}.npz")
    for path in (os.path.join(ROOT, "data", "rl_train_priors.npz"), own):
        if os.path.exists(path):
            z = np.load(path)
            if str(z["key"]) == key:
                return SubsetData(full, lines, {i: {k: z[k][i] for k in keys} for i in range(len(lines))})
    from multiprocessing import Pool
    chunks = [list(range(len(lines)))[a::workers] for a in range(workers)]
    with Pool(workers) as p:
        parts = p.map(_prior_chunk, [(lines, c) for c in chunks])
    cache = {i: v for part in parts for i, v in part.items()}
    np.savez(own, key=key, **{k: np.stack([cache[i][k] for i in range(len(lines))]) for k in keys})
    return SubsetData(full, lines, cache)


def pool_data(train_ids):
    """The whole screen as campaign targets; library, noise and priors from the training lines only."""
    return PoolData(Data(DATA), train_ids)


def check_frozen(plan):
    """Stop unless every frozen file is byte-identical to when the benchmark was frozen."""
    bad = [f for f, h in plan["frozen_code_sha256"].items() if sha256(f) != h]
    if sha256(DATA) != plan["data_sha256"]:
        bad.append("data/prism_reps.npz")
    if bad:
        raise SystemExit(f"changed since the benchmark was frozen: {bad}")


__all__ = ["DATA", "POOL", "ROOT", "ROUNDS", "WELLS", "FROZEN", "SPLIT", "PLAN", "SHARED_ESTIMATOR", "SCRIPTED",
           "FROZEN_CODE", "Planned", "scripted_planners", "learned_planner", "play_rounds", "campaign",
           "train_data", "pool_data", "check_frozen", "eligible", "line_index", "load_json", "load_rule", "sha256"]
