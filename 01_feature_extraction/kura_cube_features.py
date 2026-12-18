"""Extract integrated canopy/vegetation features from the segmented .mat cubes."""
import os, re, glob, json, warnings
from pathlib import Path
import numpy as np, pandas as pd, h5py
warnings.filterwarnings("ignore")

ROOT = Path(os.environ.get("KURA_DATA_ROOT", "kura_data"))
JUNE_DIR = ROOT/"Avg_refl_cube_june"; OCT_DIR = ROOT/"Avg_refl_cube_oct"
JUNE_CSV = JUNE_DIR/"avg_reflectance_june_correlated_zerosremoved.csv"
OCT_CSV  = OCT_DIR/"avg_reflectance_oct_correlated.csv"
OUT = ROOT/"Updated_Spectra_Caches"

TARGETS = dict(blue=480, green=550, red=670, re705=705, re720=720, re740=740,
               re783=783, nir800=800, nir860=860)

def band_index(wls, t): return int(np.argmin(np.abs(wls - t)))

def frame_features(matpath, col_stride=2):
    with h5py.File(matpath, "r") as h:
        wls = np.array(h["segWavelengths"]).ravel().astype(float)
        mask = np.array(h["segmentation_mask"]).astype(bool)   # (H,W)
        si = h["segmented_image"]                               # (96,H,W)
        idx = {k: band_index(wls, v) for k, v in TARGETS.items()}
        lo, hi = min(idx.values()), max(idx.values())
        # one strided read over the needed band span (chunks are (96,79,1))
        block = np.array(si[lo:hi+1, :, ::col_stride], dtype=np.float32)
        bands = {k: block[i - lo] for k, i in idx.items()}
    mask = mask[:, ::col_stride]
    # align mask to band plane
    bp = bands["nir800"]
    if mask.shape != bp.shape:
        if mask.T.shape == bp.shape:
            mask = mask.T
        else:
            mask = np.ones_like(bp, bool) & (bp > 0)
    m = mask & np.isfinite(bp) & (bp > 0)
    n_plant = int(m.sum())
    if n_plant < 20:
        return None
    def g(a): return bands[a][m]
    red, nir, green = g("red"), g("nir800"), g("green")
    re705, re720, re740, re783, nir860 = g("re705"), g("re720"), g("re740"), g("re783"), g("nir860")
    eps = 1e-6
    ndvi = (nir - red)/(nir + red + eps)
    ndre = (re783 - re720)/(re783 + re720 + eps)
    gndvi = (nir - green)/(nir + green + eps)
    rep = 700 + 40*((0.5*(red + re783) - re705)/(re740 - re705 + eps))
    total_px = bp.size
    feats = dict(
        plant_px=n_plant, cover_frac=n_plant/total_px,
        ndvi_mean=float(np.mean(ndvi)), ndvi_med=float(np.median(ndvi)),
        ndvi_p90=float(np.percentile(ndvi,90)), ndvi_std=float(np.std(ndvi)),
        ndre_mean=float(np.mean(ndre)), gndvi_mean=float(np.mean(gndvi)),
        nir_mean=float(np.mean(nir)), rep_mean=float(np.nanmean(rep)),
        # integrated ("amount of vegetation") = sum over canopy pixels
        int_ndvi=float(np.sum(np.clip(ndvi,0,None))),
        int_nir=float(np.sum(nir)),
        int_ndre=float(np.sum(np.clip(ndre,0,None))),
        int_gndvi=float(np.sum(np.clip(gndvi,0,None))),
    )
    return feats

def build(csv_path, data_dir, season):
    df = pd.read_csv(csv_path)
    df = df[df["Biomass(g)"].notna() & (df["Biomass(g)"]>0)].copy()
    folder = {}
    for p in os.listdir(data_dir):
        pp = data_dir/p
        if pp.is_dir():
            mo = re.search(r"(\d+)$", p)
            if mo: folder[int(mo.group(1))] = pp
    rows=[]
    for _, r in df.iterrows():
        pn = int(r["Plot_Number"]); fd = folder.get(pn)
        if fd is None: continue
        mats = sorted(glob.glob(str(fd/"*_plant_segmented.mat")))
        ff=[]
        for mp in mats:
            try:
                fe = frame_features(mp, col_stride=6)
                if fe: ff.append(fe)
            except Exception as e:
                pass
        if not ff: continue
        F = pd.DataFrame(ff)
        row = dict(season=season, plot_num=pn, biomass=float(r["Biomass(g)"]), n_frames=len(ff))
        for c in F.columns:
            row[f"{c}_mean"] = float(F[c].mean())
            row[f"{c}_max"]  = float(F[c].max())
            row[f"{c}_sum"]  = float(F[c].sum())
        rows.append(row)
        if len(rows) % 25 == 0:
            print(f"  {season}: {len(rows)} plots done", flush=True)
    return pd.DataFrame(rows)

def main():
    print("Extracting JUNE cube features...", flush=True)
    j = build(JUNE_CSV, JUNE_DIR, "June")
    j.to_parquet(OUT/"kura_cubefeats_june.parquet")
    print("JUNE:", j.shape, flush=True)
    print("Extracting OCT cube features...", flush=True)
    o = build(OCT_CSV, OCT_DIR, "Oct")
    o.to_parquet(OUT/"kura_cubefeats_oct.parquet")
    print("OCT:", o.shape, flush=True)
    print("Saved cube feature tables to", OUT)

if __name__ == "__main__":
    main()
