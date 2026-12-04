"""Play one rule on the dev campaign. Usage: ../.venv/bin/python run_campaign.py rule_v1.py"""
import csv, importlib.util, os, sys, time, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from pilot.env import Data, Campaign, play
from pilot.splits import DEV_LINE

def load(path):
    spec = importlib.util.spec_from_file_location(os.path.basename(path)[:-3], path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod

def main(path):
    data = Data(os.path.join(os.path.dirname(HERE), "data", "prism_reps.npz"))
    line = int((data.ccle_name == DEV_LINE).nonzero()[0][0])
    out = {}
    for name, p in (("yours", path), ("baseline", os.path.join(HERE, "rule_baseline.py"))):
        rule, c = load(p), Campaign(data, line, 384, 4, 96, seed=11)
        t = time.time(); r = play(c, rule); r["seconds"] = time.time() - t
        st = c.state
        r["pred"] = rule.predict(st)
        r["repeats"] = sum(len(v) == 2 for v in st.seen); r["tested"] = sum(len(v) >= 1 for v in st.seen)
        out[name] = (r, c)
    (ry, cy), (rb, cb) = out["yours"], out["baseline"]
    print(f"dev campaign: cell line from {cy.state.tissue} tissue, 384 drugs, 4 plates x 96 wells")
    for k, (r, _) in out.items():
        print(f"  {k:9s} score {r['skill']:.3f}  (drugs tested {r['tested']}, repeated {r['repeats']}, {r['seconds']:.1f} s)")
    fn = os.path.join(HERE, f"results_{os.path.basename(path)[:-3]}.csv")
    st = cy.state
    with open(fn, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["drug_index", "drug", "moa", "prior", "line_sd", "plate_sd", "reading_1", "reading_2",
                    "your_prediction", "baseline_prediction", "baseline_reading_1", "baseline_reading_2", "held_out_plate"])
        for i in range(len(st.seen)):
            v, vb = st.seen[i] + [""] * 2, cb.state.seen[i] + [""] * 2
            w.writerow([i, st.drug_names[i], st.moa[i], f"{st.prior[i]:.3f}", f"{st.line_sd[i]:.3f}",
                        f"{st.plate_sd[i]:.3f}", v[0], v[1], f"{ry['pred'][i]:.3f}", f"{rb['pred'][i]:.3f}",
                        vb[0], vb[1], f"{cy.plates[i, 2]:.3f}"])
    print("wrote", os.path.basename(fn))

if __name__ == "__main__":
    main(os.path.abspath(sys.argv[1]))
