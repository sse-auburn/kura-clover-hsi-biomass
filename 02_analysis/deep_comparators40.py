"""
Deep-learning comparators under the CISE protocol """
import os
import csv, sys
from pathlib import Path
import numpy as np, torch, torch.nn as nn
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent; RES = HERE / "results"
CACHE = Path(os.environ.get("KURA_DATA_ROOT", "kura_data")) / "Updated_Spectra_Caches"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
D = np.load(RES / "splits40_cise.npz"); X, y, season, plot = D["X"], D["y"], D["season"], D["plot"]; SEEDS = D["seeds"]
NSPEC = 96

def r2(yt, yp): return float(1 - np.sum((yt - yp) ** 2) / np.sum((yt - yt.mean()) ** 2))
def met(yt, yp):
    return dict(R2=r2(yt, yp), R2_corr=float(np.corrcoef(yt, yp)[0, 1] ** 2) if np.std(yp) > 1e-12 else 0.0,
                RMSE=float(np.sqrt(np.mean((yt - yp) ** 2))), MAE=float(np.mean(np.abs(yt - yp))),
                Spearman=float(spearmanr(yt, yp).correlation), n=int(len(yt)))
def smear_back(p_log, oof_res): return np.clip(np.exp(p_log) * np.mean(np.exp(oof_res)) - 1, 0, None)

# ---------------- spectral Transformer ----------------
class SpecT(nn.Module):
    def __init__(self, n_extra, d=32, p=0.3):
        super().__init__()
        self.emb = nn.Linear(1, d); self.pos = nn.Parameter(torch.randn(1, NSPEC, d) * 0.02)
        self.tr = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, d * 2, dropout=p, batch_first=True), 2)
        self.ex = nn.Sequential(nn.Linear(n_extra, 48), nn.ReLU(), nn.Linear(48, 24), nn.ReLU())
        self.head = nn.Sequential(nn.Dropout(p), nn.Linear(d + 24, 32), nn.ReLU(), nn.Dropout(p), nn.Linear(32, 1))
    def forward(self, s, e):
        x = self.emb(s.unsqueeze(-1)) + self.pos; x = self.tr(x).mean(1)
        return self.head(torch.cat([x, self.ex(e)], 1)).squeeze(1)

def fit_transformer(Ztr, yl, seed, epochs=120):
    T = lambda a: torch.tensor(a, dtype=torch.float32, device=DEV)
    S, E, Y = T(Ztr[:, :NSPEC]), T(Ztr[:, NSPEC:]), T(yl)
    torch.manual_seed(seed); m = SpecT(E.shape[1]).to(DEV); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-3)
    rng = np.random.RandomState(seed); n = len(Ztr)
    for _ in range(epochs):
        m.train(); perm = rng.permutation(n)
        for i in range(0, n, 32):
            bi = perm[i:i + 32]; loss = nn.functional.mse_loss(m(S[bi], E[bi]), Y[bi]); opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    return lambda Z: m(T(Z[:, :NSPEC]), T(Z[:, NSPEC:])).detach().cpu().numpy()

def run_transformer(rep):
    tr, te = D[f"tr_{rep}"], D[f"te_{rep}"]
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8; Ztr, Zte = (X[tr] - mu) / sd, (X[te] - mu) / sd; yl = np.log1p(y[tr])
    # smearing factor from 5-fold OOF residuals on the training partition (as for CISE)
    oof = np.zeros(len(tr)); folds = np.random.RandomState(1).permutation(len(tr)) % 5
    for k in range(5):
        f = fit_transformer(Ztr[folds != k], yl[folds != k], int(rep) * 10 + k); oof[folds == k] = f(Ztr[folds == k])
    f = fit_transformer(Ztr, yl, int(rep)); return smear_back(f(Zte), yl - oof), te

# ---------------- patch CNNs ----------------
class CNN3D(nn.Module):
    def __init__(self, p=0.3):
        super().__init__()
        self.net = nn.Sequential(nn.Conv3d(1, 8, (7, 3, 3), padding=(3, 1, 1)), nn.BatchNorm3d(8), nn.ReLU(), nn.MaxPool3d(2),
                                 nn.Conv3d(8, 16, (5, 3, 3), padding=(2, 1, 1)), nn.BatchNorm3d(16), nn.ReLU(), nn.MaxPool3d(2),
                                 nn.Conv3d(16, 32, (3, 3, 3), padding=(1, 1, 1)), nn.BatchNorm3d(32), nn.ReLU(), nn.AdaptiveAvgPool3d(1), nn.Flatten())
        self.head = nn.Sequential(nn.Dropout(p), nn.Linear(32, 32), nn.ReLU(), nn.Dropout(p), nn.Linear(32, 1))
    def forward(self, x): return self.head(self.net(x.unsqueeze(1))).squeeze(1)

class CNN2D(nn.Module):
    def __init__(self, p=0.3):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(96, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
                                 nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
                                 nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.head = nn.Sequential(nn.Dropout(p), nn.Linear(64, 32), nn.ReLU(), nn.Dropout(p), nn.Linear(32, 1))
    def forward(self, x): return self.head(self.net(x)).squeeze(1)

def load_patches():
    P, L, K = [], [], []
    for tag, sea in (("june", 0), ("oct", 1)):
        d = np.load(CACHE / f"compact_{tag}.npz", allow_pickle=True)
        P.append(d["patches"]); K += [(sea, int(p)) for p in d["plot_ids"]]
    return np.concatenate(P), K

torch.backends.cudnn.benchmark = True
PTG = None  # all canopy patches held on the GPU (set in main)
def fit_cnn(cls, Xp, yl, seed, epochs=35, bs=64):
    """Xp: index array into PTG (patches stay on the GPU; mixed-precision forward pass)."""
    Xp = torch.as_tensor(np.asarray(Xp), device=DEV)
    torch.manual_seed(seed); rng = np.random.RandomState(seed)
    m = cls().to(DEV); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-4)
    Y = torch.tensor(yl, dtype=torch.float32, device=DEV); n = len(Xp)
    for _ in range(epochs):
        m.train(); perm = rng.permutation(n)
        for i in range(0, n, bs):
            bi = np.sort(perm[i:i + bs]); xb = PTG[Xp[bi]]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = m(xb)
            loss = nn.functional.mse_loss(out.float(), Y[bi]); opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    def pred(Xe):
        out = []
        with torch.no_grad():
            Xe = torch.as_tensor(np.asarray(Xe), device=DEV)
            for i in range(0, len(Xe), 256):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out.append(m(PTG[Xe[i:i + 256]]).float().cpu().numpy())
        return np.concatenate(out)
    return pred

def main(which):
    outf = RES / f"deep40_{which}_runs.csv"
    # resumable: completed splits are read back and skipped, so an interrupted run continues where it stopped
    rows = list(csv.DictReader(open(outf))) if outf.exists() else []
    done = {int(r["rep"]) for r in rows if r["model"] != "CISE"}
    if which == "transformer":
        for rep in SEEDS:
            if int(rep) in done: continue
            p, te = run_transformer(rep); rows.append(dict(model="Spectral Transformer", rep=int(rep), subset="all test plots", **met(y[te], p)))
            rows.append(dict(model="CISE", rep=int(rep), subset="all test plots", **met(y[te], D[f"cise_{rep}"])))
            print(rows[-2], flush=True); write(rows, outf)
        return
    global PTG
    Pt, keys = load_patches(); key_idx = {}
    PTG = torch.from_numpy(np.ascontiguousarray(Pt, dtype=np.float32)).to(DEV); print("patches on GPU:", tuple(PTG.shape), flush=True)
    for i, k in enumerate(keys): key_idx.setdefault(k, []).append(i)
    plot_key = [(int(s_), int(p_)) for s_, p_ in zip(season, plot)]
    has = np.array([k in key_idx for k in plot_key]); print("plots with patches:", has.sum(), flush=True)
    cls = CNN3D if which == "cnn3d" else CNN2D
    for rep in SEEDS:
        if int(rep) in done: continue
        tr, te = D[f"tr_{rep}"], D[f"te_{rep}"]; cise = D[f"cise_{rep}"]
        trp = tr[has[tr]]; tep_mask = has[te]; tep = te[tep_mask]
        def patches_of(idx):
            ii = np.concatenate([key_idx[plot_key[j]] for j in idx]); owner = np.concatenate([[j] * len(key_idx[plot_key[j]]) for j in idx])
            return ii, owner
        ii, own = patches_of(trp); yl = np.log1p(y[own])
        # smearing from plot-level OOF residuals (3 folds over training plots to bound GPU time)
        folds = np.random.RandomState(1).permutation(len(trp)) % 3; oof = np.zeros(len(trp))
        for k in range(3):
            a, ao = patches_of(trp[folds != k]); f = fit_cnn(cls, a, np.log1p(y[ao]), int(rep) * 10 + k)
            b, bo = patches_of(trp[folds == k]); pb = f(b)
            for jj, j in enumerate(trp[folds == k]): oof[np.where(trp == j)[0][0]] = pb[bo == j].mean()
        f = fit_cnn(cls, ii, yl, int(rep)); b, bo = patches_of(tep); pb = f(b)
        plog = np.array([pb[bo == j].mean() for j in tep]); p = smear_back(plog, np.log1p(y[trp]) - oof)
        name = "3D CNN" if which == "cnn3d" else "2D CNN"
        rows.append(dict(model=name, rep=int(rep), subset="patched test plots", **met(y[tep], p)))
        rows.append(dict(model="CISE", rep=int(rep), subset="patched test plots", **met(y[tep], cise[tep_mask])))
        print(rows[-2], "| CISE", round(rows[-1]["R2"], 3), flush=True); write(rows, outf)

def write(rows, f):
    with open(f, "w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

if __name__ == "__main__":
    main(sys.argv[1])
