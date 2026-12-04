"""Shared helpers for the RL compute pilot: paths, the frozen split, training-only priors, hashes."""
import hashlib, importlib.util, json, os
from multiprocessing import Pool

import numpy as np

from pilot.env import Data

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "prism_reps.npz")
FROZEN = os.path.join(ROOT, "rl", "frozen")
SPLIT = os.path.join(FROZEN, "split.json")
GRADER = os.path.join(FROZEN, "grader.json")
# Grader and fixed rules: their bytes are recorded when the split is frozen and checked before evaluation.
GRADER_FILES = ["pilot/env.py", "agent_work/rule_v2.py", "agent_work/rule_baseline.py", "pilot/rule_screen_once.py"]
POOL, ROUNDS, WELLS = 384, 4, 96          # v0 campaign: 384 drugs, 4 plates x 96 wells
EVAL_SEEDS = (11, 12, 13)                 # v0 campaign seeds, shared by every policy (paired)


def sha256(path):
    h = hashlib.sha256()
    with open(path if os.path.isabs(path) else os.path.join(ROOT, path), "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def load_rule(rel):
    path = os.path.join(ROOT, rel)
    spec = importlib.util.spec_from_file_location(os.path.basename(rel)[:-3], path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_json(path):
    with open(path) as f:
        return json.load(f)


def line_index(d, ids):
    """Row of each cell line, by DepMap ID (unique; some lines have no CCLE name)."""
    return [int(np.flatnonzero(d.depmap_id == i)[0]) for i in ids]


def check_grader():
    """Stop unless the grader, fixed rules and split are byte-identical to when they were frozen."""
    g = load_json(GRADER)
    bad = [f for f, h in g["sha256"].items() if sha256(f) != h]
    if bad:
        raise SystemExit(f"changed since the split was frozen: {bad}")
    return g


class SubsetData(Data):
    """The screen restricted to some cell lines. Priors (median, between-line SD, plate noise, q05)
    come from the other lines of the subset only, so a subset of training lines never reads an
    evaluation line's plates, not even through the priors."""

    def __init__(self, full, lines, cache=None):
        lines = np.asarray(lines)
        self.R, self.m, self.v = full.R[lines], full.m[lines], full.v[lines]
        self.complete = full.complete[lines]
        self.broad_id, self.name, self.moa = full.broad_id, full.name, full.moa
        self.depmap_id, self.ccle_name, self.tissue = full.depmap_id[lines], full.ccle_name[lines], full.tissue[lines]
        self._cache = {} if cache is None else cache

    def prior(self, line):
        if line not in self._cache:
            self._cache[line] = Data.prior(self, line)
        return self._cache[line]


class PoolData(Data):
    """The whole screen as campaign targets, but drug eligibility (q05), plate noise, between-line SD and
    priors come only from a fixed reference pool of lines, minus the target line if it is in the pool.
    With the training lines as the pool, no evaluation line enters any campaign's library, noise or priors.
    Uses pilot/env.py's own prior formula (Data.prior) on the pool, so the grader code is untouched; for a
    training line the result equals training's leave-one-out prior exactly (same lines, same order)."""

    def __init__(self, full, pool_ids):
        self._full = full
        self.R, self.m, self.v, self.complete = full.R, full.m, full.v, full.complete
        self.broad_id, self.name, self.moa = full.broad_id, full.name, full.moa
        self.depmap_id, self.ccle_name, self.tissue = full.depmap_id, full.ccle_name, full.tissue
        self.pool = line_index(full, pool_ids)
        self._cache = {}

    def prior(self, line):
        if line not in self._cache:
            rows = [L for L in self.pool if L != line] + [line]
            self._cache[line] = Data.prior(SubsetData(self._full, rows), len(rows) - 1)
        return self._cache[line]


def _prior_chunk(args):
    import warnings; warnings.filterwarnings("ignore")
    lines, chunk = args
    sub = SubsetData(Data(DATA), lines)
    return {i: Data.prior(sub, i) for i in chunk}


def train_data(full, ids, workers=6):
    """SubsetData over the training lines, with leave-one-out priors cached in data/ (not committed)."""
    lines = line_index(full, ids)
    key = hashlib.sha256(",".join(ids).encode()).hexdigest()
    path = os.path.join(ROOT, "data", "rl_train_priors.npz")
    keys = ("prior", "line_sd", "plate_sd", "q05")
    if os.path.exists(path):
        z = np.load(path)
        if str(z["key"]) == key:
            return SubsetData(full, lines, {i: {k: z[k][i] for k in keys} for i in range(len(lines))})
    chunks = [list(range(len(lines)))[a::workers] for a in range(workers)]
    with Pool(workers) as p:
        parts = p.map(_prior_chunk, [(lines, c) for c in chunks])
    cache = {i: v for part in parts for i, v in part.items()}
    np.savez(path, key=key, **{k: np.stack([cache[i][k] for i in range(len(lines))]) for k in keys})
    return SubsetData(full, lines, cache)


def eligible(d, line):
    """A campaign needs POOL drugs that are complete on this line and active on the other lines."""
    return int((d.complete[line] & (d.prior(line)["q05"] < -1)).sum()) >= POOL
