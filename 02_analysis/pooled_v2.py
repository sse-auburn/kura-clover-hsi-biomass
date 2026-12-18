"""Pooled 40-split evaluation of TabPFN alone and as a sixth CISE base learner."""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
warnings.filterwarnings("ignore")
sys.argv = [sys.argv[0], "none", "-1"] + sys.argv[1:]  # round2_completion reads argv[2] as n_jobs
import round2_completion as RC
from tabpfn import TabPFNRegressor

OUT = RC.OUT / "pooled_v2_runs.csv"
X, y, s = RC.data(); G = RC.groups()
SETS = {"full": list(range(X.shape[1])), "54": sorted(G["Canopy extent"] + G["Canopy-integrated VI"] + G["Vegetation indices"])}

def tp(): return TabPFNRegressor(device="cuda", random_state=0, ignore_pretraining_limits=True)

def stack_fit_predict(Xtr, ytr, Xte, with_tabpfn=True):
    sc = StandardScaler().fit(Xtr); Z, Zt = sc.transform(Xtr), sc.transform(Xte); yl = np.log1p(ytr)
    L = RC.learners(Xtr.shape[1]); kf = KFold(5, shuffle=True, random_state=1)
    nL = len(L) + int(with_tabpfn); oof = np.zeros((len(Z), nL)); B = np.zeros((len(Zt), nL))
    for j, mdl in enumerate(L):
        for tr, va in kf.split(Z):
            m = mdl.__class__(**mdl.get_params()); m.fit(Z[tr], yl[tr]); oof[va, j] = np.ravel(m.predict(Z[va]))
        B[:, j] = np.ravel(mdl.fit(Z, yl).predict(Zt))
    if with_tabpfn:
        for tr, va in kf.split(Z): oof[va, -1] = tp().fit(Z[tr], yl[tr]).predict(Z[va])
        B[:, -1] = tp().fit(Z, yl).predict(Zt)
    meta = Ridge(alpha=1.0).fit(oof, yl); smear = float(np.mean(np.exp(yl - meta.predict(oof))))
    pl = np.clip(meta.predict(B), 0, yl.max() + 1.0)
    return np.clip((1 + np.expm1(pl)) * smear - 1, 0, None), meta.coef_

def tabpfn_alone(Xtr, ytr, Xte):
    sc = StandardScaler().fit(Xtr); Z, Zt = sc.transform(Xtr), sc.transform(Xte); yl = np.log1p(ytr)
    kf = KFold(5, shuffle=True, random_state=1); oof = np.zeros(len(Z))
    for tr, va in kf.split(Z): oof[va] = tp().fit(Z[tr], yl[tr]).predict(Z[va])
    smear = float(np.mean(np.exp(yl - oof)))  # Duan smearing from out-of-fold residuals
    return np.clip((1 + np.expm1(tp().fit(Z, yl).predict(Zt))) * smear - 1, 0, None)

if __name__ == "__main__":
    which = sys.argv[3] if len(sys.argv) > 3 else "both"; sets = SETS if which == "both" else {which: SETS[which]}
    from load_pooled_v2 import load as _load
    done = _load() if OUT.exists() else pd.DataFrame(columns=["model", "rep"])
    for rep in RC.SEEDS:
        tr, te = RC.split(y, rep)
        for tag, cols in sets.items():
            # CISE on the 54-feature set is in the ablation runs and TabPFN [full] in newprimary.py (np_preds.csv)
            for model in ((f"TabPFN [{tag}]",) if tag == "54" else ()) + (f"CISE+TabPFN [{tag}]",):
                if ((done.model == model) & (done.rep == rep)).any(): continue
                a, b = X[tr][:, cols], X[te][:, cols]; extra = {}
                if model.startswith("TabPFN"): p = tabpfn_alone(a, y[tr], b)
                else:
                    p, w = stack_fit_predict(a, y[tr], b, with_tabpfn=model.startswith("CISE+")); extra = {f"w{i}": v for i, v in enumerate(w)}
                row = dict(model=model, rep=rep, n_feat=len(cols), **RC.metrics(y[te], p), **extra)
                pd.DataFrame([row]).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
                print(model, rep, round(row["R2"], 3), flush=True)
