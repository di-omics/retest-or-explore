"""Train the learned well-picking policy on the scaling benchmark's training lines.

This is the replay pilot's REINFORCE run: rl/train.py's rollout and Adam are imported unchanged, and the loop
below is rl/train.py's, line for line (same features, network, batch, rollouts, learning rate, seeds and
campaign seeds). Only three things differ: the split comes from scaling/frozen/split.json, the priors cache is
keyed by the training lines, and checkpoints are saved at more training budgets.
Identity check: run on the pilot's split, it reproduces the pilot's checkpoint bit for bit:
    python -m scaling.train --split rl/frozen/split.json --seed 0 --episodes 256 --checkpoints 0,256 --out DIR
    (then compare DIR/runs/seed0/ep00256.npz with rl/out/runs/seed0/ep00256.npz)

Usage: python -m scaling.train --seed 0 [--episodes 16384] [--checkpoints 0,64,256,1024,4096,16384] [--out scaling/out]
"""
import argparse, csv, json, os, platform, time, warnings
warnings.filterwarnings("ignore")

import numpy as np

from pilot.env import Campaign, Data
from rl.policy import MLPPolicy
from rl.train import ESTIMATOR, REFERENCE, Adam, rollout
from scaling.common import DATA, POOL, ROUNDS, SPLIT, WELLS, eligible, load_json, load_rule, sha256, train_data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=16384)
    ap.add_argument("--checkpoints", default="0,64,256,1024,4096,16384")
    ap.add_argument("--batch", type=int, default=8, help="campaigns per update")
    ap.add_argument("--rollouts", type=int, default=4, help="rollouts per campaign")
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--hidden", type=int, default=16)
    ap.add_argument("--split", default=SPLIT)
    ap.add_argument("--out", default="scaling/out")
    a = ap.parse_args()
    per_update = a.batch * a.rollouts
    ckpts = sorted({int(x) for x in a.checkpoints.split(",")})
    assert all(c % per_update == 0 and c <= a.episodes for c in ckpts) and a.episodes % per_update == 0
    out = os.path.join(a.out, "runs", f"seed{a.seed}")
    os.makedirs(out, exist_ok=True)

    t_wall, t_cpu = time.time(), time.process_time()
    split = load_json(a.split)
    td = train_data(Data(DATA), split["train"])
    lines = [i for i in range(len(td.ccle_name)) if eligible(td, i)]
    est, ref_rule = load_rule(ESTIMATOR), load_rule(REFERENCE)
    setup = dict(wall=time.time() - t_wall, cpu=time.process_time() - t_cpu)

    rng = np.random.default_rng([a.seed, 7])
    pol = MLPPolicy(a.hidden, seed=a.seed)
    opt = Adam(pol.p, a.lr)
    meta = dict(seed=a.seed, episodes=a.episodes, checkpoints=ckpts, batch=a.batch, rollouts=a.rollouts,
                lr=a.lr, hidden=a.hidden, n_params=pol.n_params, train_lines_eligible=len(lines),
                train_lines_in_split=len(split["train"]), split=os.path.relpath(os.path.abspath(a.split)),
                estimator=ESTIMATOR,
                code_sha256={f: sha256(f) for f in ("rl/policy.py", "rl/train.py", "pilot/env.py", ESTIMATOR,
                                                    "scaling/train.py", "scaling/common.py")},
                monitoring="per training campaign, reward minus the standard rule's wells with the same estimator; not used for gradients",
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
