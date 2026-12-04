"""Checks before training: gradients, the action interface, and that training never reads evaluation lines.
Usage: python -m rl.check_policy"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np

from pilot.env import Campaign, Data
from rl.common import DATA, POOL, ROUNDS, SPLIT, WELLS, PoolData, check_grader, eligible, load_json, train_data
from rl.policy import FEATURES, MLPPolicy, features, pl_logp_grad, pl_sample


def main():
    rng = np.random.default_rng(0)
    # 1. Plackett-Luce log-probability gradient against finite differences
    s = rng.normal(0, 2, 40)
    order = pl_sample(s, 12, rng)
    lp, g = pl_logp_grad(s, order)
    num = np.array([(pl_logp_grad(s + e, order)[0] - pl_logp_grad(s - e, order)[0]) / 2e-6
                    for e in np.eye(40) * 1e-6])
    assert np.max(np.abs(num - g)) < 1e-5, np.max(np.abs(num - g))
    # brute force on a tiny case: probabilities of all ordered pairs from 4 items sum to 1
    s4 = rng.normal(0, 1, 4)
    tot = sum(np.exp(pl_logp_grad(s4, np.array([i, j]))[0]) for i in range(4) for j in range(4) if i != j)
    assert abs(tot - 1) < 1e-12, tot
    print("ok  Plackett-Luce log-probability and gradient (finite differences; probabilities sum to 1)")
    # 2. network gradient against finite differences
    pol = MLPPolicy(16, seed=1)
    X, gs = rng.normal(0, 1, (30, len(FEATURES))), rng.normal(0, 1, 30)
    an = pol.backward(X, pol.forward(X)[1], gs)
    for k, v in pol.p.items():
        flat = v.reshape(-1)
        for j in rng.choice(flat.size, 5, replace=False):
            old = flat[j]
            flat[j] = old + 1e-6; up = pol.forward(X)[0] @ gs
            flat[j] = old - 1e-6; dn = pol.forward(X)[0] @ gs
            flat[j] = old
            assert abs((up - dn) / 2e-6 - an[k].reshape(-1)[j]) < 1e-5
    print(f"ok  network gradient (finite differences; {pol.n_params} parameters)")
    # 3. split: training, new evaluation and v0 evaluation lines are disjoint; grader unchanged
    check_grader()
    sp = load_json(SPLIT)
    tr, ne, v0 = set(sp["train"]), set(sp["new_eval_untouched"]), set(sp["v0_eval_previously_inspected"])
    assert not (tr & ne) and not (tr & v0) and not (ne & v0) and not (ne & set(sp["v0_touched"]))
    print(f"ok  split disjoint: {len(tr)} training, {len(ne)} untouched evaluation, {len(v0)} v0 evaluation lines; grader hashes match")
    # 4. training data holds training lines only; one campaign with the policy is a valid v0 campaign
    full = Data(DATA)
    td = train_data(full, sp["train"])
    assert set(td.depmap_id) == tr and len(td.depmap_id) == len(tr) and not (set(td.depmap_id) & (ne | v0))
    line = next(i for i in range(len(td.ccle_name)) if eligible(td, i))
    c = Campaign(td, line, POOL, ROUNDS, WELLS, seed=1000)
    st = c.state
    while st.round < st.rounds:
        cand, Xf = features(st)
        assert Xf.shape == (cand.size, len(FEATURES)) and np.all(np.isfinite(Xf))
        req = pol.plan(st)
        assert len(req) == len(set(req)) == min(WELLS, cand.size) and all(len(st.seen[i]) < 2 for i in req)
        assert len(c.run_round(req)) == len(req)
    assert sum(len(v) for v in st.seen) == ROUNDS * WELLS
    # 5. evaluation pool: training lines only; for a training line it equals training's leave-one-out prior
    pd_ = PoolData(full, sp["train"])
    assert set(full.depmap_id[pd_.pool]) == tr and not (set(full.depmap_id[pd_.pool]) & (ne | v0))
    L_tr = int(np.flatnonzero(full.depmap_id == td.depmap_id[line])[0])
    same = all(np.array_equal(pd_.prior(L_tr)[k], td.prior(line)[k], equal_nan=True) for k in td.prior(line))
    assert same, "pool prior differs from training prior"
    L_ev = int(np.flatnonzero(full.depmap_id == sorted(ne)[0])[0])
    assert L_ev not in pd_.pool and len([L for L in pd_.pool if L != L_ev]) == len(tr)
    print(f"ok  evaluation reference pool = the {len(tr)} training lines only (no evaluation line); for a training "
          f"line its prior equals training's leave-one-out prior exactly")
    print(f"ok  policy fills every well with a new measurement or a first repeat "
          f"({sum(len(v) == 2 for v in st.seen)} repeats in a test campaign on training line {td.depmap_id[line]})")


if __name__ == "__main__":
    main()
