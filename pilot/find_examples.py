"""List surprising first readings that have an untested same-mechanism partner (for the worked example)."""
import sys, warnings, numpy as np; warnings.filterwarnings("ignore")
from pilot.env import Data, Campaign
from pilot.reference import moa_pooled_estimate
from pilot.policies import RetestSurprises

d = Data()
rng = np.random.default_rng(7)
lines = rng.choice(np.flatnonzero(d.complete.sum(1) >= 3000), 40, replace=False)
rows = []
for L in lines:
    c = Campaign(d, L, 384, 4, 96, seed=1); st = c.state
    c.run_round(RetestSurprises(2.0).plan(st))           # plate 1: 96 new drugs, library order
    for i, v in enumerate(st.seen):
        if len(v) != 1: continue
        z = (v[0] - st.prior[i]) / st.plate_sd[i]
        if abs(z) < 2 or not st.moa[i]: continue
        mates = [j for j in range(len(st.seen)) if j != i and st.moa[j] == st.moa[i] and not st.seen[j]]
        if not mates: continue
        A, B, C = c.plates[i]
        rows.append((abs(z), d.ccle_name[L], st.drug_names[i], st.moa[i], st.prior[i], A, B, C,
                     st.drug_names[mates[0]], c.plates[mates[0], 0], c.plates[mates[0], 2], st.prior[mates[0]]))
rows.sort(key=lambda r: -r[0])
print("z | line | drug | moa | prior | A | B | C || mate | mate A | mate C | mate prior")
for r in rows[:25]:
    print(f"{r[0]:4.1f} | {r[1]:22s} | {r[2][:22]:22s} | {r[3][:28]:28s} | {r[4]:5.2f} | {r[5]:5.2f} | {r[6]:5.2f} | {r[7]:5.2f} || {r[8][:18]:18s} | {r[9]:5.2f} | {r[10]:5.2f} | {r[11]:5.2f}")
print(len(rows), "candidates")
