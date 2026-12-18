"""Reader for results/pooled_v2_runs.csv (rows of stacked models carry extra meta-learner weight fields w0..w5)."""
import csv, numpy as np, pandas as pd
from pathlib import Path
F = Path(__file__).resolve().parent / "results" / "pooled_v2_runs.csv"
COLS = ["model", "rep", "n_feat", "R2", "R2_corr", "RMSE", "MAE", "Spearman", "bias"]
def load():
    rows = []
    for i, r in enumerate(csv.reader(open(F))):
        if i == 0 or r[0] == "model": continue
        d = dict(zip(COLS, r[:9])); d.update({f"w{j}": float(v) for j, v in enumerate(r[9:])}); rows.append(d)
    D = pd.DataFrame(rows)
    for c in COLS[1:]: D[c] = pd.to_numeric(D[c])
    D["rep"] = D.rep.astype(int); return D.drop_duplicates(["model", "rep"], keep="last")
