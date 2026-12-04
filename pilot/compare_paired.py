"""Paired comparison of rules on the fresh lines over several campaign seeds, with a bootstrap over lines.

Usage: python -m pilot.compare_paired rule.py [rule.py ...]
Also prints the ceiling: the score of knowing each drug's true effect, below 1 because plate C is noisy.
"""
import importlib.util, os, sys, warnings, numpy as np; warnings.filterwarnings("ignore")
from pilot.env import Data, Campaign, play
from pilot.splits import FRESH_LINES

def load(p):
    s = importlib.util.spec_from_file_location(os.path.basename(p)[:-3], p)
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m

def main(paths, seeds=(11, 12, 13)):
    d = Data(); lines = [int((d.ccle_name == n).nonzero()[0][0]) for n in FRESH_LINES]
    rules = {os.path.basename(p)[:-3]: load(p) for p in paths}
    mse = {k: np.zeros((len(lines), len(seeds))) for k in rules}; mp = np.zeros((len(lines), len(seeds)))
    noise = np.zeros((len(lines), len(seeds)))
    for a, L in enumerate(lines):
        for b, s in enumerate(seeds):
            noise[a, b] = np.mean(np.var(Campaign(d, L, 384, 4, 96, seed=s).plates, 1, ddof=1))
            for k, r in rules.items():
                out = play(Campaign(d, L, 384, 4, 96, seed=s), r); mse[k][a, b] = out["mse"]; mp[a, b] = out["mse_prior"]
    pooled = lambda m, idx=slice(None): 1 - m[idx].sum() / mp[idx].sum()
    rng = np.random.default_rng(0)
    boots = [rng.integers(0, len(lines), len(lines)) for _ in range(4000)]
    names = list(rules)
    print(f"{len(lines)} fresh lines x {len(seeds)} campaign seeds")
    for k in names:
        print(f"  {k:18s} pooled {pooled(mse[k]):.3f}")
    print(f"  {'ceiling':18s} pooled {pooled(noise):.3f}")
    for x, y in [("rule_v2", "rule_v1"), ("rule_v1", "rule_baseline"), ("rule_v2", "rule_baseline"), ("rule_v2", "ref_rule")]:
        if x in mse and y in mse:
            diff = pooled(mse[x]) - pooled(mse[y])
            bd = [pooled(mse[x], i) - pooled(mse[y], i) for i in boots]
            wins = np.mean((1 - mse[x] / mp) > (1 - mse[y] / mp))
            print(f"  {x} - {y}: {diff:+.3f}  (95% interval over lines {np.quantile(bd, .025):+.3f} to {np.quantile(bd, .975):+.3f}; wins {wins:.0%} of {mse[x].size} campaigns)")

if __name__ == "__main__":
    main(sys.argv[1:])
