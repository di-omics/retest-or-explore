"""One decision, replayed three ways with real plates. Usage: python -m pilot.worked_example LINE DRUG"""
import sys, copy, warnings, numpy as np; warnings.filterwarnings("ignore")
from pilot.env import Data, Campaign
from pilot.reference import moa_pooled_estimate
from pilot.policies import RetestSurprises

def main(line_name, drug_name):
    d = Data()
    L = int(np.flatnonzero(d.ccle_name == line_name)[0])
    c = Campaign(d, L, 384, 4, 96, seed=1); st = c.state
    c.run_round(RetestSurprises(2.0).plan(st))          # plate 1: 96 untested drugs in library order
    i = int(np.flatnonzero(st.drug_names == drug_name)[0])
    p, s = st.prior[i], st.plate_sd[i]
    print(f"Cell line {line_name} ({st.tissue}); library of {len(st.seen)} drugs; plate 1 read.")
    print(f"{drug_name} ({st.moa[i]}): prior {p:.2f} (other lines: median), between-line SD {st.line_sd[i]:.2f}, "
          f"plate noise SD {s:.2f}; plate A reads {st.seen[i][0]:.2f} = {(st.seen[i][0]-p)/s:.1f} noise SDs from the prior.")
    mates = [j for j in range(len(st.seen)) if j != i and st.moa[j] == st.moa[i]]
    for j in mates:
        print(f"   same mechanism in library: {st.drug_names[j]:20s} prior {st.prior[j]:5.2f}  tested yet: {bool(st.seen[j])}")
    new = [j for j in range(len(st.seen)) if not st.seen[j]]
    related = [j for j in mates if not st.seen[j]]
    unrelated = [j for j in new if st.moa[j] != st.moa[i]][0]
    options = [("repeat it", i)] + [(f"test related {st.drug_names[related[0]]}", related[0])] * bool(related) \
              + [(f"test unrelated {st.drug_names[unrelated]}", unrelated)]
    base = moa_pooled_estimate(st)
    C = c.plates[:, 2]
    touched = sorted({i, *[j for _, j in options]})
    print(f"\nHeld-out plate C (never shown): " + ", ".join(f"{st.drug_names[j]} {C[j]:.2f}" for j in touched))
    print(f"Before the next well: estimates " + ", ".join(f"{st.drug_names[j]} {base[j]:.2f}" for j in touched))
    for label, j in options:
        st2 = copy.deepcopy(st)
        reading = c.plates[j, len(st2.seen[j])]
        st2.seen[j].append(float(reading))
        est = moa_pooled_estimate(st2)
        err_before = sum((base[k] - C[k]) ** 2 for k in touched)
        err_after = sum((est[k] - C[k]) ** 2 for k in touched)
        print(f"- {label:34s} reads {reading:5.2f} -> estimates " +
              ", ".join(f"{st.drug_names[k]} {est[k]:.2f}" for k in touched) +
              f" | squared error on these drugs {err_before:.2f} -> {err_after:.2f}")

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
