"""Compare measurement rules on the same campaigns. Usage: python -m pilot.simulate N_LINES POOL PLATES WELLS"""
import sys, numpy as np, warnings
warnings.filterwarnings("ignore")
from pilot.env import Data, Campaign, play
from pilot.policies import PriorOnly, ScreenOnce, RetestSurprises
from pilot.reference import StaticVOI, AdaptiveVOI

def main():
    n_lines, pool, rounds, rsize = map(int, sys.argv[1:5])
    data = Data("data/prism_reps.npz")
    rng = np.random.default_rng(7)
    lines = rng.choice(np.flatnonzero(data.complete.sum(1) >= 3000), n_lines, replace=False)
    pols = [PriorOnly(), ScreenOnce(), RetestSurprises(2.0), RetestSurprises(3.0), StaticVOI(), AdaptiveVOI()]
    tot = {p.name: np.zeros(2) for p in pols}
    per = {p.name: [] for p in pols}
    for L in lines:
        for p in pols:
            r = play(Campaign(data, L, pool, rounds, rsize, seed=1), p)
            tot[p.name] += [r["mse"], r["mse_prior"]]
            per[p.name].append(r["skill"])
    print(f"{pool} drugs, {rounds} plates x {rsize} wells, {n_lines} cell lines; skill = 1 - MSE/MSE(prior), pooled")
    for k in tot:
        print(f"  {k:42s} {1 - tot[k][0]/tot[k][1]:7.3f}   wins vs baseline: "
              f"{np.mean(np.array(per[k]) > np.array(per[pols[2].name])):.0%}")

if __name__ == "__main__":
    main()
