"""Judge: score rules on the 20 fresh cell lines. Usage: python -m pilot.judge_fresh rule.py [rule.py ...]"""
import importlib.util, os, sys, warnings, numpy as np; warnings.filterwarnings("ignore")
from pilot.env import Data, Campaign, play
from pilot.splits import FRESH_LINES

def load(path):
    spec = importlib.util.spec_from_file_location(os.path.basename(path)[:-3], path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

def main(paths):
    data = Data()
    lines = [int((data.ccle_name == n).nonzero()[0][0]) for n in FRESH_LINES]
    rows = {}
    for p in paths:
        rule = load(p)
        res = [play(Campaign(data, L, 384, 4, 96, seed=11), rule) for L in lines]
        rows[os.path.basename(p)] = res
    base = rows[os.path.basename(paths[0])]
    for k, res in rows.items():
        pooled = 1 - sum(r["mse"] for r in res) / sum(r["mse_prior"] for r in res)
        wins = np.mean([r["skill"] > b["skill"] for r, b in zip(res, base)])
        print(f"  {k:28s} pooled score {pooled:.3f}   beats {os.path.basename(paths[0])} on {wins:.0%} of {len(res)} lines")

if __name__ == "__main__":
    main(sys.argv[1:])
