"""Freeze the scaling benchmark before any training or test-line play.

1. Test set: a fresh, seeded draw of 80 cell lines that no earlier work evaluated or inspected (the replay
   pilot's "untouched lines left for training": never in v0's work, never in any evaluation). A test line
   must have the 384 complete, active drugs a campaign needs, judged with the training lines as the pool.
2. Training lines: every other line of the population except v0's 20 evaluation lines, which v0's agent
   inspected. The pilot's 60 evaluation lines join training here: they were scored once, and nothing in this
   benchmark is tuned on them.
3. The analysis plan, including the prespecified error level: the pooled error that fixed sampling (screen
   each drug once) reaches with all 384 wells, computed on the training lines only.
Refuses to overwrite. --check redraws everything and confirms the committed split and plan are identical.

Usage: python -m scaling.freeze [--check] [--workers 6]
"""
import argparse, json, os, sys, time, warnings
warnings.filterwarnings("ignore")
from multiprocessing import Pool

import numpy as np

from pilot.env import Data
from rl.common import SPLIT as PILOT_SPLIT
from scaling.common import (DATA, FROZEN, FROZEN_CODE, PLAN, POOL, ROUNDS, SCRIPTED, SHARED_ESTIMATOR, SPLIT, WELLS,
                            Planned, campaign, eligible, load_json, load_rule, play_rounds, pool_data, sha256)

DRAW_SEED = 20261205
N_TEST = 80
TEST_SEEDS = [11, 12, 13]          # v0's and the pilot's campaign seeds; training uses 1000 and up
RL_SEEDS = [0, 1, 2, 3]
BUDGETS = [0, 64, 256, 1024, 4096, 16384]


def draw(pilot, full):
    population = sorted(pilot["names"])
    excluded = sorted(pilot["v0_eval_previously_inspected"])
    # The pilot's training lines that v0's work never ran a rule on or printed (the pilot counts them as
    # untouched_lines_left_for_training): never inspected, never evaluated.
    candidates = sorted(set(pilot["train"]) - set(pilot["v0_touched"]))
    assert len(population) == pilot["population_size"]
    assert len(candidates) == pilot["untouched_lines_left_for_training"]
    order = [candidates[i] for i in np.random.default_rng(DRAW_SEED).permutation(len(candidates))]
    test, skipped, k = order[:N_TEST], [], N_TEST
    while True:
        train = sorted(set(population) - set(excluded) - set(test))
        d = pool_data(train)
        bad = [t for t in test if not eligible(d, int(np.flatnonzero(full.depmap_id == t)[0]))]
        if not bad:
            break
        skipped += bad
        test = [t for t in test if t not in bad] + order[k:k + len(bad)]
        k += len(bad)
    return population, excluded, test, train, skipped, d


_W = {}


def _init(train):
    warnings.filterwarnings("ignore")
    _W["d"] = pool_data(train)
    shared = load_rule(SHARED_ESTIMATOR)
    _W["planner"] = Planned(load_rule(SCRIPTED[0][1]), shared.predict)


def _target_campaign(task):
    line_id, seed = task
    L, c = campaign(_W["d"], line_id, seed)
    return line_id, seed, [(r["wells"], r["mse"], r["mse_prior"]) for r in play_rounds(c, _W["planner"])]


def build(workers):
    pilot = load_json(PILOT_SPLIT)
    full = Data(DATA)
    population, excluded, test, train, skipped, d = draw(pilot, full)
    names = {i: pilot["names"][i] for i in population}
    train_ok = [t for t in train if eligible(d, int(np.flatnonzero(full.depmap_id == t)[0]))]
    split = dict(
        about="Scaling benchmark split, frozen before any training or test-line play. Lines are DepMap IDs.",
        population=f"the replay pilot's population: {len(population)} lines with at least 3000 complete drug readings",
        draw={"seed": DRAW_SEED, "n_test": N_TEST,
              "from": "the pilot's training lines that v0's work never touched "
                      f"({pilot['untouched_lines_left_for_training']} lines: never inspected, never evaluated)",
              "skipped_not_enough_active_drugs": skipped},
        test=sorted(test),
        train=train,
        train_note="every population line except the test lines and v0's 20 evaluation lines; includes the "
                   "pilot's 60 evaluation lines, which were scored once and are not test lines here",
        excluded_v0_eval_previously_inspected=excluded,
        names=names)
    tasks = [(t, s) for t in train_ok for s in TEST_SEEDS]
    t0 = time.time()
    with Pool(workers, initializer=_init, initargs=(train,)) as p:
        res = p.map(_target_campaign, tasks, chunksize=4)
    mse = np.array([[r[1] for r in rows] for _, _, rows in res])
    mp = np.array([rows[0][2] for _, _, rows in res])
    curve = {str(w): round(float(mse[:, j].sum() / mp.sum()), 6) for j, w in enumerate([96, 192, 288, 384])}
    target = round(float(mse[:, -1].sum() / mp.sum()), 6)
    plan = dict(
        question="At the same well budget, does a policy trained by RL at increasing training budgets beat fixed "
                 "sampling and the strongest scripted rule at predicting held-out drug responses on cell lines it "
                 "never saw, and where does extra RL training stop helping?",
        data=dict(file="data/prism_reps.npz", what="PRISM Repurposing 19Q4 primary screen (2.5 uM), 3 replicate "
                  "plates per (cell line, drug); historical readings replayed, no experiment runs"),
        campaign=dict(drugs=POOL, plates=ROUNDS, wells_per_plate=WELLS, library="active (pilot/env.py)",
                      test_campaign_seeds=TEST_SEEDS,
                      reveal="each drug's 3 historical plates are shuffled into A (first test), B (repeat) and "
                             "C (held out, used only for scoring)",
                      repeats="a repeat reads plate B, a real independent replicate of the same line and drug; "
                              "at most one repeat per drug; every reading, first test or repeat, takes one well"),
        pool="drug library, plate noise and priors from the training lines only (rl.common.PoolData)",
        estimator=f"{SHARED_ESTIMATOR} predict, unchanged: the same prediction function for every planner",
        planners=dict(
            scripted=[dict(name=n, file=f, what=w) for n, f, w in SCRIPTED],
            rl=dict(seeds=RL_SEEDS, budgets_episodes=BUDGETS, play="deterministic: each plate's top-scoring wells",
                    training="scaling/train.py: the pilot's REINFORCE (rl/train.py's rollout and Adam), 14 features, "
                             "16 hidden units, 8 campaigns x 4 rollouts per update, Adam lr 0.02, training lines only")),
        metrics=dict(
            error_by_plate="pooled error E(w) = sum of MSE / sum of prior MSE over the test campaigns, after 96, "
                           "192, 288 and 384 wells (E(0) = 1); skill = 1 - E",
            final="E and skill at 384 wells",
            wells_to_target="the first well count at which E(w) <= the target, linear between plate ends with "
                            "E(0) = 1; 'not reached' if E(384) > target; also the share of campaigns at or below "
                            "the target after each plate",
            rl="per budget: each training seed, and the mean over the 4 seeds"),
        target=dict(definition="E(384) of fixed sampling (screen_once) on the training lines, campaign seeds "
                               "11-13, with leave-one-out priors from the other training lines",
                    value=target, error_by_plate_on_training_lines=curve, campaigns=len(tasks),
                    training_lines_used=len(train_ok)),
        uncertainty=dict(draws=4000, lines="resample test lines with replacement (each keeps its 3 campaigns), "
                         "numpy default_rng(0)", seeds="for seed means, also resample the 4 training seeds with "
                         "replacement in each draw, numpy default_rng(1)", interval="2.5% and 97.5% quantiles"),
        decision_rules=dict(
            winner="the highest skill at 384 wells; a planner wins only if the 95% interval of its difference "
                   "with every other planner lies above 0; otherwise the top planners are reported as tied",
            rl_plateau="extra RL training stops helping at the smallest budget B such that, for every larger "
                       "budget B', the 95% interval of skill(B') - skill(B) (mean over seeds) includes 0 or "
                       "lies below it"),
        frozen_code_sha256={f: sha256(f) for f in FROZEN_CODE},
        data_sha256=sha256(DATA))
    return split, plan, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    if not a.check and (os.path.exists(SPLIT) or os.path.exists(PLAN)):
        sys.exit("scaling/frozen/ exists: the benchmark is frozen (use --check)")
    split, plan, secs = build(a.workers)
    if a.check:
        same = split == load_json(SPLIT) and {k: v for k, v in plan.items() if k != "split_sha256"} == \
            {k: v for k, v in load_json(PLAN).items() if k != "split_sha256"}
        print("frozen split and plan reproduce exactly" if same else "MISMATCH with the frozen split or plan")
        sys.exit(0 if same else 1)
    os.makedirs(FROZEN, exist_ok=True)
    with open(SPLIT, "w") as f:
        json.dump(split, f, indent=1)
    plan["split_sha256"] = sha256(SPLIT)
    with open(PLAN, "w") as f:
        json.dump(plan, f, indent=1)
    print(f"test {len(split['test'])} lines, train {len(split['train'])} lines, skipped "
          f"{split['draw']['skipped_not_enough_active_drugs']}; target E(384) = {plan['target']['value']} "
          f"from {plan['target']['campaigns']} training campaigns in {secs:.0f} s")


if __name__ == "__main__":
    main()
