"""Train the learned well-picking policy by REINFORCE on training lines only.

Each episode is one simulated campaign that replays historical PRISM plate readings (4 plates x 96 wells,
384 drugs) on a training line, with priors computed from the other training lines. The policy samples
each plate's 96 wells (Plackett-Luce); the reward is the campaign's score against that line's held-out
plate C, with predictions from rule v2's estimator. Each update plays B campaigns K times each and uses
the other K-1 rollouts of the same campaign as the baseline (leave-one-out), then takes an Adam step.
For monitoring only (never used for gradients), the fixed baseline's wells with the same estimator are
also played on each training campaign, so the logged curve compares like with like.
Checkpoints at the listed episode counts come from one run per seed, so the low and high budgets share
their seed and their first campaigns.

Usage: python -m rl.train --seed 0 --episodes 4096 --checkpoints 0,256,1024,4096 [--out rl/out]
"""
import argparse, csv, json, os, platform, time, warnings
warnings.filterwarnings("ignore")

import numpy as np

from pilot.env import Campaign, Data
from rl.common import DATA, POOL, ROUNDS, SPLIT, WELLS, eligible, load_json, load_rule, sha256, train_data
from rl.policy import MLPPolicy, features, pl_logp_grad, pl_sample

ESTIMATOR = "agent_work/rule_v2.py"
REFERENCE = "agent_work/rule_baseline.py"


def rollout(c, pol, est, rng):
    """Play one campaign with sampled wells; return reward, summed log-prob gradient, repeats."""
    st = c.state
    grads = {k: np.zeros_like(v) for k, v in pol.p.items()}
    while st.round < st.rounds:
        cand, X = features(st)
        if cand.size == 0:
            c.run_round([])
            continue
        s, H = pol.forward(X)
        order = pl_sample(s, min(st.round_size, cand.size), rng)
        _, g = pl_logp_grad(s, order)
        for k, v in pol.backward(X, H, g).items():
            grads[k] += v
        c.run_round(cand[order])
    r = c.score(est.predict(st))["skill"]
    return r, grads, sum(len(v) == 2 for v in st.seen)


class Adam:
    def __init__(self, params, lr, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps, self.t = lr, b1, b2, eps, 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def ascend(self, params, grads):
        self.t += 1
        for k in params:
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * grads[k]
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * grads[k] ** 2
            mh, vh = self.m[k] / (1 - self.b1 ** self.t), self.v[k] / (1 - self.b2 ** self.t)
            params[k] += self.lr * mh / (np.sqrt(vh) + self.eps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=4096)
    ap.add_argument("--checkpoints", default="0,256,1024,4096")
    ap.add_argument("--batch", type=int, default=8, help="campaigns per update")
    ap.add_argument("--rollouts", type=int, default=4, help="rollouts per campaign")
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--hidden", type=int, default=16)
    ap.add_argument("--out", default="rl/out")
    a = ap.parse_args()
    per_update = a.batch * a.rollouts
    ckpts = sorted({int(x) for x in a.checkpoints.split(",")})
    assert all(c % per_update == 0 and c <= a.episodes for c in ckpts) and a.episodes % per_update == 0
    out = os.path.join(a.out, "runs", f"seed{a.seed}")
    os.makedirs(out, exist_ok=True)

    t_wall, t_cpu = time.time(), time.process_time()
    split = load_json(SPLIT)
    td = train_data(Data(DATA), split["train"])
    lines = [i for i in range(len(td.ccle_name)) if eligible(td, i)]
    est, ref_rule = load_rule(ESTIMATOR), load_rule(REFERENCE)
    setup = dict(wall=time.time() - t_wall, cpu=time.process_time() - t_cpu)

    rng = np.random.default_rng([a.seed, 7])
    pol = MLPPolicy(a.hidden, seed=a.seed)
    opt = Adam(pol.p, a.lr)
    meta = dict(seed=a.seed, episodes=a.episodes, checkpoints=ckpts, batch=a.batch, rollouts=a.rollouts,
                lr=a.lr, hidden=a.hidden, n_params=pol.n_params, train_lines_eligible=len(lines),
                train_lines_in_split=len(split["train"]), estimator=ESTIMATOR,
                code_sha256={f: sha256(f) for f in ("rl/policy.py", "rl/train.py", "pilot/env.py", ESTIMATOR)},
                monitoring="per training campaign, reward minus the fixed baseline's wells with the same estimator; not used for gradients",
                setup_seconds=setup, machine=dict(platform=platform.platform(), processor=platform.processor(),
                                                  cpus=os.cpu_count(), threads_per_run=1),
                saved={})
    log = open(os.path.join(out, "train_log.csv"), "w", newline="")
    w = csv.writer(log)
    w.writerow(["update", "episodes", "mean_reward", "mean_reward_minus_reference", "mean_repeats",
                "wall_seconds", "cpu_seconds"])
    t0w, t0c = time.time(), time.process_time()
    ep, upd, cseed = 0, 0, 1000

    def save():
        path = os.path.join(out, f"ep{ep:05d}.npz")
        pol.save(path)
        meta["saved"][str(ep)] = dict(file=os.path.basename(path), updates=upd, episodes=ep,
                                      wells_replayed=ep * ROUNDS * WELLS, estimator_calls=ep,
                                      train_wall_seconds=round(time.time() - t0w, 1),
                                      train_cpu_seconds=round(time.process_time() - t0c, 1))
        with open(os.path.join(out, "meta.json"), "w") as f:
            json.dump(meta, f, indent=1)

    while True:
        if ep in ckpts:
            save()
        if ep >= a.episodes:
            break
        total = {k: np.zeros_like(v) for k, v in pol.p.items()}
        rewards, reps, gaps = [], [], []
        for _ in range(a.batch):
            line = int(rng.choice(lines))
            group = [rollout(Campaign(td, line, POOL, ROUNDS, WELLS, seed=cseed), pol, est, rng)
                     for _ in range(a.rollouts)]
            c = Campaign(td, line, POOL, ROUNDS, WELLS, seed=cseed)
            while c.state.round < c.state.rounds:
                c.run_round(ref_rule.plan(c.state))
            ref = c.score(est.predict(c.state))["skill"]
            gaps += [g[0] - ref for g in group]
            cseed += 1
            r = np.array([g[0] for g in group])
            adv = r - (r.sum() - r) / (len(r) - 1)          # leave-one-out baseline
            for (_, g, nrep), av in zip(group, adv):
                for k in total:
                    total[k] += av * g[k]
                reps.append(nrep)
            rewards += list(r)
        opt.ascend(pol.p, {k: v / per_update for k, v in total.items()})
        ep += per_update
        upd += 1
        w.writerow([upd, ep, f"{np.mean(rewards):.4f}", f"{np.mean(gaps):+.4f}", f"{np.mean(reps):.1f}",
                    f"{time.time() - t0w:.1f}", f"{time.process_time() - t0c:.1f}"])
        log.flush()
    log.close()
    print(f"seed {a.seed}: {ep} episodes, {upd} updates, {time.time() - t0w:.0f} s")


if __name__ == "__main__":
    main()
