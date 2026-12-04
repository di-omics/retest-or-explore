"""Freeze the cell-line split for the RL compute pilot. Run once, before any training; refuses to overwrite.

All sets come from the 375 lines with at least 3,000 complete drug readings, the population v0 drew from.
- v0_touched: every line v0 work ran a rule on or printed: the dev line and the 20 v0 evaluation lines
  (default_rng(2026), 21 lines) and the exploration and worked-example lines (default_rng(7), 12 and 40 lines).
- v0_eval_previously_inspected: v0's 20 evaluation lines. Reused here for evaluation only, and labelled
  previously inspected: v0's scores on them were seen before this experiment was designed.
- new_eval_untouched: 60 lines drawn from the population minus v0_touched. No rule had been scored on them.
- train: the rest of the population (it includes the v0 dev line and the other v0_touched lines, which are
  never evaluated here). Training priors are computed from training lines only.
Every line still contributes to the dataset-wide noise summaries v0 looked at, and to the priors of
evaluation campaigns, as in v0.

Usage: python -m rl.splits
"""
import json, os, sys, warnings
warnings.filterwarnings("ignore")

import numpy as np

from pilot.env import Data
from pilot.splits import DEV_LINE, FRESH_LINES
from rl.common import DATA, FROZEN, GRADER, GRADER_FILES, SPLIT, EVAL_SEEDS, eligible, sha256

N_NEW_EVAL = 60
DRAW_SEED = 20261204


def main():
    if os.path.exists(SPLIT):
        sys.exit(f"{SPLIT} exists: the split is frozen")
    d = Data(DATA)
    pop = np.flatnonzero(d.complete.sum(1) >= 3000)
    touched = set()
    for seed, n in ((2026, 21), (7, 12), (7, 40)):
        touched |= {int(L) for L in np.random.default_rng(seed).choice(pop, n, replace=False)}
    by_name = lambda ns: [int(np.flatnonzero(d.ccle_name == n)[0]) for n in ns]   # v0 names are unique
    v0_eval = by_name(FRESH_LINES)
    assert set(v0_eval) | set(by_name([DEV_LINE])) <= touched
    untouched = [int(L) for L in pop if int(L) not in touched]
    new_eval, skipped = [], []
    for L in np.random.default_rng(DRAW_SEED).permutation(untouched):
        if len(new_eval) == N_NEW_EVAL:
            break
        (new_eval if eligible(d, int(L)) else skipped).append(int(L))
    held = set(new_eval) | set(v0_eval)
    train = [int(L) for L in pop if int(L) not in held]
    name = lambda ls: sorted(str(d.depmap_id[L]) for L in ls)
    split = dict(
        ids="lines are DepMap IDs; names maps them to CCLE names (5 population lines have none)",
        population="cell lines with at least 3000 complete drug readings (as in v0)",
        population_size=len(pop),
        v0_touched=name(touched),
        v0_eval_previously_inspected=name(v0_eval),
        new_eval_untouched=name(new_eval),
        new_eval_skipped_too_few_active_drugs=name(skipped),
        untouched_lines_left_for_training=len(untouched) - len(new_eval) - len(skipped),
        train=name(train),
        names={str(d.depmap_id[L]): str(d.ccle_name[L]) for L in pop},
        draw_seed=DRAW_SEED,
        eval_campaign_seeds=list(EVAL_SEEDS),
        training_campaign_seeds="1000 and up, never an evaluation seed",
    )
    os.makedirs(FROZEN, exist_ok=True)
    with open(SPLIT, "w") as f:
        json.dump(split, f, indent=1)
    with open(GRADER, "w") as f:
        json.dump(dict(sha256={p: sha256(p) for p in GRADER_FILES + ["rl/frozen/split.json"]}), f, indent=1)
    print(f"population {len(pop)} | v0 touched {len(touched)} | untouched {len(untouched)} | "
          f"new eval {len(new_eval)} (skipped {len(skipped)} with too few active drugs) | "
          f"v0 eval {len(v0_eval)} | train {len(train)}")


if __name__ == "__main__":
    main()
