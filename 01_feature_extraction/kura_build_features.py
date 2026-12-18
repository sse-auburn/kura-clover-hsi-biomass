"""Kura HSI cross-season feature builder."""
import os, re, glob, json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("KURA_DATA_ROOT", "kura_data"))
JUNE_DIR = ROOT / "Avg_refl_cube_june"
OCT_DIR  = ROOT / "Avg_refl_cube_oct"
JUNE_CSV = JUNE_DIR / "avg_reflectance_june_correlated_zerosremoved.csv"
OCT_CSV  = OCT_DIR  / "avg_reflectance_oct_correlated.csv"
OUT_DIR  = ROOT / "Updated_Spectra_Caches"
OUT_DIR.mkdir(exist_ok=True)


def spectral_cols(df):
    out = []
    for c in df.columns:
        try:
            float(c); out.append(c)
        except Exception:
            pass
    return out


def load_frame_data(plot_dir):
    """Return (spectra NxB, areas N, frame_names, wavelengths) for a plot folder."""
    refl_files = sorted(glob.glob(str(plot_dir / "*_avg_reflectance.csv")))
    spec, areas, names, wl = [], [], [], None
    for rf in refl_files:
        s = pd.read_csv(rf)
        if wl is None:
            wl = s["wavelength_nm"].values.astype(float)
        spec.append(s["reflectance"].values.astype(float))
        base = os.path.basename(rf).replace("_avg_reflectance.csv", "")
        af = plot_dir / f"{base}_plant_area.csv"
        a = np.nan
        if af.exists():
            adf = pd.read_csv(af)
            # column Plant_Area_Pixels
            for c in adf.columns:
                if "Plant_Area_Pixels" == c:
                    a = float(adf[c].values[0]); break
        areas.append(a)
        names.append(base)
    if not spec:
        return None
    return np.array(spec), np.array(areas, float), names, wl


def build_season(csv_path, data_dir, season):
    df = pd.read_csv(csv_path)
    scols = spectral_cols(df)
    wls = [float(c) for c in scols]
    df = df[df["Biomass(g)"].notna() & (df["Biomass(g)"] > 0)].copy()

    # map plot_num -> folder
    folder_by_num = {}
    for p in os.listdir(data_dir):
        pd_ = data_dir / p
        if not pd_.is_dir():
            continue
        m = re.search(r"(\d+)$", p)
        if m:
            folder_by_num[int(m.group(1))] = pd_

    rows = []
    for _, r in df.iterrows():
        pn = int(r["Plot_Number"])
        raw = r[scols].values.astype(float)           # unweighted plot mean (== frame mean)
        aw = raw.copy(); bf = raw.copy()
        n_frames = 1
        area_mean = np.nan; area_max = np.nan; area_pct_mean = np.nan
        fd = folder_by_num.get(pn)
        if fd is not None:
            res = load_frame_data(fd)
            if res is not None:
                spec, areas, names, wl = res
                n_frames = spec.shape[0]
                if np.all(np.isfinite(areas)) and areas.sum() > 0:
                    w = areas / areas.sum()
                    aw = (spec * w[:, None]).sum(0)
                    bf = spec[np.argmax(areas)]
                    area_mean = float(np.nanmean(areas)); area_max = float(np.nanmax(areas))
                else:
                    aw = spec.mean(0); bf = spec[0]
                # plant area percentage
                pcts = []
                for nm in names:
                    af = fd / f"{nm}_plant_area.csv"
                    if af.exists():
                        adf = pd.read_csv(af)
                        if "Plant_Area_Percentage" in adf.columns:
                            pcts.append(float(adf["Plant_Area_Percentage"].values[0]))
                if pcts:
                    area_pct_mean = float(np.mean(pcts))
        row = {"season": season, "plot_num": pn, "biomass": float(r["Biomass(g)"]),
               "n_frames": n_frames, "plant_area_mean": area_mean,
               "plant_area_max": area_max, "plant_area_pct_mean": area_pct_mean}
        for wl_, v in zip(wls, raw): row[f"b_{wl_}"] = v
        for wl_, v in zip(wls, aw):  row[f"aw_{wl_}"] = v
        for wl_, v in zip(wls, bf):  row[f"bf_{wl_}"] = v
        rows.append(row)
    out = pd.DataFrame(rows)
    return out, wls


def main():
    jdf, wls = build_season(JUNE_CSV, JUNE_DIR, "June")
    odf, _   = build_season(OCT_CSV,  OCT_DIR,  "Oct")
    jdf.to_parquet(OUT_DIR / "kura_plotlevel_june.parquet")
    odf.to_parquet(OUT_DIR / "kura_plotlevel_oct.parquet")
    manifest = {
        "wavelengths_nm": wls, "n_bands": len(wls),
        "june_plots": int(len(jdf)), "oct_plots": int(len(odf)),
        "june_biomass": [float(jdf.biomass.min()), float(jdf.biomass.max()), float(jdf.biomass.mean())],
        "oct_biomass":  [float(odf.biomass.min()), float(odf.biomass.max()), float(odf.biomass.mean())],
        "june_area_weighted_plots": int((jdf.plant_area_mean.notna()).sum()),
        "oct_area_weighted_plots":  int((odf.plant_area_mean.notna()).sum()),
        "band_prefixes": {"b_": "unweighted plot mean (== CSV)",
                          "aw_": "plant-area-weighted plot mean",
                          "bf_": "best (max area) frame spectrum"},
    }
    with open(OUT_DIR / "kura_feature_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print("June:", jdf.shape, "Oct:", odf.shape)
    print("June area-weighted plots:", manifest["june_area_weighted_plots"],
          "Oct:", manifest["oct_area_weighted_plots"])
    print("Saved to", OUT_DIR)


if __name__ == "__main__":
    main()
