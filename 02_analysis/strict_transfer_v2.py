"""Strict Spring(June)->Fall(October) transfer: candidate models """
import os
import sys, types, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr, rankdata, norm
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import r2_score
warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent; OUT = HERE / "results" / "strict_v2_runs.csv"
ROOT = Path(os.environ.get("KURA_DATA_ROOT", "kura_data"))
sys.path.insert(0, str(ROOT / "scripts"))
try: import matplotlib  # noqa
except ImportError:
    mpl = types.ModuleType("matplotlib"); mpl.use = lambda *a, **k: None
    sys.modules["matplotlib"] = mpl; sys.modules["matplotlib.pyplot"] = types.ModuleType("matplotlib.pyplot")
import kura_strict_model as K

Xj, yj, cj, Xo, yo, co, op, names = K.load(); names = np.array(names)
SPEC = np.array([n.startswith("d1_") for n in names]); NOSPEC = ~SPEC
AREA = [list(names).index(n) for n in ("area", "int_nir")]

def z(X): return (X - X.mean(0)) / (X.std(0) + 1e-8)
def qn(X):  # rank-Gaussian (quantile) normalisation within a season
    return np.column_stack([norm.ppf((rankdata(c) - 0.5) / len(c)) for c in X.T])
def r2c(a, b): return 0.0 if np.std(b) < 1e-12 else float(np.corrcoef(a, b)[0, 1] ** 2)

def tabpfn(Ztr, ytr, Zte, seed=0):
    from tabpfn import TabPFNRegressor
    m = TabPFNRegressor(device="cuda", random_state=seed, ignore_pretraining_limits=True)
    return m.fit(Ztr, np.log1p(ytr)).predict(Zte)

def shift_weights(Ztr, Zte):
    """Unsupervised covariate-shift correction: density ratio p_Fall(x)/p_Spring(x) from a domain classifier."""
    D = np.vstack([Ztr, Zte]); d = np.r_[np.zeros(len(Ztr)), np.ones(len(Zte))]
    clf = LogisticRegression(C=0.05, max_iter=5000).fit(D, d); p = clf.predict_proba(Ztr)[:, 1]
    w = p / (1 - p); w = np.clip(w / w.mean(), 0.05, 20); return w / w.mean()

def ens_w(Ztr, ytr, Zte, w=None):
    ms = K._members(); out = []
    for m in ms:
        m.fit(Ztr, np.log1p(ytr), sample_weight=w); out.append(m.predict(Zte))
    return np.mean(out, 0)

METHODS = {
    "Ensemble (published), per-season z": lambda a, b, ya: ens_w(z(a), ya, z(b)),
    "Ensemble, per-season z, no derivative spectra": lambda a, b, ya: ens_w(z(a[:, NOSPEC]), ya, z(b[:, NOSPEC])),
    "Ensemble + covariate-shift weights": lambda a, b, ya: ens_w(z(a), ya, z(b), shift_weights(z(a[:, NOSPEC]), z(b[:, NOSPEC]))),
    "Ensemble, per-season quantile norm": lambda a, b, ya: ens_w(qn(a), ya, qn(b)),
    "Allometric (log A, log int-NIR)": lambda a, b, ya: LinearRegression().fit(np.log1p(a[:, AREA]), np.log1p(ya)).predict(np.log1p(b[:, AREA])),
    "TabPFN, per-season z": lambda a, b, ya: tabpfn(z(a), ya, z(b)),
    "TabPFN, per-season z, no derivative spectra": lambda a, b, ya: tabpfn(z(a[:, NOSPEC]), ya, z(b[:, NOSPEC])),
    "TabPFN, per-season quantile, no derivative spectra": lambda a, b, ya: tabpfn(qn(a[:, NOSPEC]), ya, qn(b[:, NOSPEC])),
}

if __name__ == "__main__":
    thrs = [int(t) for t in sys.argv[1].split(",")] if len(sys.argv) > 1 else [0, 1500, 2300, 3000, 4000]
    only = sys.argv[2].split("|") if len(sys.argv) > 2 else list(METHODS)
    done = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame(columns=["method", "threshold_px"])
    for thr in thrs:
        jm, om = cj >= thr, co >= thr
        for name in only:
            if ((done.method == name) & (done.threshold_px == thr)).any(): continue
            p = METHODS[name](Xj[jm], Xo[om], yj[jm]); yt = yo[om]
            row = dict(method=name, threshold_px=thr, n_train=int(jm.sum()), n_test=int(om.sum()), R2_corr=r2c(yt, np.expm1(p)),
                       R2_corr_log=r2c(np.log1p(yt), p), Spearman=float(spearmanr(yt, p).correlation))
            print(row, flush=True)
            pd.DataFrame([row]).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
