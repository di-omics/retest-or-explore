"""Build data/prism_reps.npz from the PRISM Repurposing 19Q4 primary screen (replicate level).

Usage: python pilot/prepare.py data/raw/prism19q4 data/prism_reps.npz
Keeps the HTS screen at 2.5 uM, experimental compounds with exactly 3 replicate plates (X1, X2, X3).
"""
import sys
import numpy as np
import pandas as pd

src, out = sys.argv[1], sys.argv[2]
ti = pd.read_csv(f"{src}/primary-screen-replicate-treatment-info.csv")
ti = ti[(ti.perturbation_type == "experimental_treatment") & (ti.screen_id == "HTS")].copy()
ti["rep"] = ti.detection_plate.str.extract(r"_X(\d)$")[0].astype(int) - 1
n_rep = ti.groupby("broad_id").rep.nunique()
ti = ti[ti.broad_id.isin(n_rep[n_rep == 3].index)]
lfc = pd.read_csv(f"{src}/primary-screen-logfold-change.csv", index_col=0)
cells = pd.read_csv(f"{src}/primary-screen-cell-line-info.csv")
cpd = ti.drop_duplicates("broad_id").sort_values("broad_id")
cidx = {c: i for i, c in enumerate(cpd.broad_id)}
R = np.full((lfc.shape[0], len(cpd), 3), np.nan, dtype=np.float32)
for name, b, r in zip(ti.column_name, ti.broad_id, ti.rep):
    if name in lfc.columns:
        R[:, cidx[b], r] = lfc[name].values
lines = pd.DataFrame({"depmap_id": lfc.index}).merge(
    cells.drop_duplicates("depmap_id")[["depmap_id", "ccle_name", "primary_tissue"]], how="left")
np.savez_compressed(
    out, R=R, broad_id=cpd.broad_id.to_numpy(dtype="U"), name=cpd.name.fillna("").to_numpy(dtype="U"),
    moa=cpd.moa.fillna("").to_numpy(dtype="U"), target=cpd.target.fillna("").to_numpy(dtype="U"),
    depmap_id=lines.depmap_id.to_numpy(dtype="U"), ccle_name=lines.ccle_name.fillna("").to_numpy(dtype="U"),
    tissue=lines.primary_tissue.fillna("").to_numpy(dtype="U"))
print(f"wrote {out}: {R.shape[0]} lines x {R.shape[1]} compounds x 3 replicate plates; "
      f"{np.isfinite(R).all(2).mean():.1%} of pairs have all 3")
