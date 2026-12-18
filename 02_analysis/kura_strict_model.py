"""STRICT June->October biomass model (train June only; October never used for training or normalization-fitting in the deployable mode)."""
import os
import sys, json, warnings
from pathlib import Path
import numpy as np, pandas as pd, joblib
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from scipy.signal import savgol_filter
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import ElasticNet
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
warnings.filterwarnings("ignore")

ROOT = Path(os.environ.get("KURA_DATA_ROOT", "kura_data"))
CACHE = ROOT/"Updated_Spectra_Caches"; OUT = ROOT/"Processing"/"results_kura_cross_season"/"strict_model"
OUT.mkdir(parents=True, exist_ok=True)
WLS = json.load(open(CACHE/"kura_feature_manifest.json"))["wavelengths_nm"]
FRAME_PX = 910112  # total pixels per frame (for % coverage reporting)
DEFAULT_THR = 2300  # ~0.25% canopy coverage; reliability detection limit
SEED = 0

def snv(X): m=X.mean(1,keepdims=True); s=X.std(1,keepdims=True); return (X-m)/np.maximum(s,1e-8)
def build_features(P, C, rep="bf_"):
    bcol=lambda t: P[f"{rep}{min(WLS,key=lambda w:abs(w-t))}"].values
    spec=savgol_filter(snv(np.column_stack([P[f"{rep}{w}"].values for w in WLS])),11,2,deriv=1,axis=1)
    eps=1e-8; ndvi=(bcol(800)-bcol(670))/(bcol(800)+bcol(670)+eps); ndre=(bcol(783)-bcol(720))/(bcol(783)+bcol(720)+eps); gndvi=(bcol(800)-bcol(550))/(bcol(800)+bcol(550)+eps)
    A=P["plant_area_mean"].fillna(P["plant_area_mean"].median()).values; Amax=P["plant_area_max"].fillna(P["plant_area_max"].median()).values
    base=pd.DataFrame(dict(area=A,areamax=Amax,logarea=np.log1p(A),int_ndvi=A*ndvi,int_nir=A*bcol(800),int_ndre=A*ndre,ndvi=ndvi,ndre=ndre,gndvi=gndvi))
    cc=[c for c in C.columns if c not in ("season","plot_num","biomass","n_frames")]
    m=P[["plot_num"]].merge(C[["plot_num"]+cc],on="plot_num",how="left").drop(columns=["plot_num"]); m=m.fillna(m[cc].median())
    names=[f"d1_{w}" for w in WLS]+list(base.columns)+list(m.columns)
    return np.nan_to_num(np.column_stack([spec,base.values,m.values]).astype(float)), names

def _members():
    return [RandomForestRegressor(500,min_samples_leaf=3,n_jobs=-1,random_state=SEED),
            HistGradientBoostingRegressor(max_iter=500,learning_rate=0.05,max_depth=3,l2_regularization=1.0,random_state=SEED),
            ElasticNet(alpha=0.01,l1_ratio=0.5,max_iter=5000,random_state=SEED)]
def ens_fit(Xtr,ytr):
    ms=[m.fit(Xtr,np.log1p(ytr)) or m for m in _members()]; return ms
def ens_pred(ms,Xte): return np.mean([np.expm1(m.predict(Xte)) for m in ms],axis=0)
def r2c(yt,yp):
    yt,yp=np.asarray(yt,float),np.asarray(yp,float)
    return 0.0 if len(yt)<3 or np.std(yp)<1e-12 else float(np.corrcoef(yt,yp)[0,1]**2)
def mets(yt,yp):
    return dict(R2_corr=r2c(yt,yp),Spearman=float(spearmanr(yt,yp).correlation),
                R2_coefdet=float(r2_score(yt,yp)),RMSE_g=float(mean_squared_error(yt,yp)**.5),
                MAE_g=float(mean_absolute_error(yt,yp)),n=int(len(yt)))

def load():
    J=pd.read_parquet(CACHE/"kura_plotlevel_june.parquet"); O=pd.read_parquet(CACHE/"kura_plotlevel_oct.parquet")
    CJ=pd.read_parquet(CACHE/"kura_cubefeats_june.parquet"); CO=pd.read_parquet(CACHE/"kura_cubefeats_oct.parquet")
    Xj,names=build_features(J,CJ); Xo,_=build_features(O,CO)
    return (Xj,J.biomass.values,J["plant_area_mean"].fillna(0).values,
            Xo,O.biomass.values,O["plant_area_mean"].fillna(0).values,O.plot_num.values.astype(int),names)

def evaluate(thr=DEFAULT_THR):
    Xj,yj,cj,Xo,yo,co,op,names=load()
    res={}
    for tag,(jm,om) in {"all":(cj>=0,co>=0), f"gated>={thr}px":(cj>=thr,co>=thr)}.items():
        # per-season (transductive)
        Ztr=(Xj[jm]-Xj[jm].mean(0))/(Xj[jm].std(0)+1e-8); Zte=(Xo[om]-Xo[om].mean(0))/(Xo[om].std(0)+1e-8)
        p_ps=ens_pred(ens_fit(Ztr,yj[jm]),Zte)
        # train_std (deployable)
        sc=StandardScaler().fit(Xj[jm]); p_ts=ens_pred(ens_fit(sc.transform(Xj[jm]),yj[jm]),sc.transform(Xo[om]))
        res[tag]=dict(per_season=mets(yo[om],p_ps), train_std=mets(yo[om],p_ts),
                      n_train=int(jm.sum()), n_test=int(om.sum()),
                      preds=dict(plot=op[om].tolist(), y_true=yo[om].tolist(), y_pred_per_season=p_ps.tolist(), y_pred_train_std=p_ts.tolist()))
    json.dump({k:{kk:vv for kk,vv in v.items() if kk!="preds"} for k,v in res.items()},
              open(OUT/"strict_metrics.json","w"),indent=2,default=float)
    pd.DataFrame(res[f"gated>={thr}px"]["preds"]).to_csv(OUT/"strict_gated_predictions.csv",index=False)
    print(f"Canopy coverage gate = {thr}px (~{100*thr/FRAME_PX:.2f}% of frame)\n")
    for tag,v in res.items():
        print(f"[{tag}]  n_train={v['n_train']}  n_test={v['n_test']}")
        print(f"   per-season (max corr):  R2_corr={v['per_season']['R2_corr']:.3f}  Spearman={v['per_season']['Spearman']:.2f}  R2cd={v['per_season']['R2_coefdet']:.2f}")
        print(f"   train-std (deployable): R2_corr={v['train_std']['R2_corr']:.3f}  Spearman={v['train_std']['Spearman']:.2f}  R2cd={v['train_std']['R2_coefdet']:.2f}  RMSE={v['train_std']['RMSE_g']:.2f}g")
    # figure
    g=res[f"gated>={thr}px"]["preds"]
    fig,ax=plt.subplots(1,2,figsize=(11.5,4.6))
    ax[0].scatter(g["y_true"],g["y_pred_per_season"],s=52,alpha=.8,edgecolors="#14201a",linewidths=.4,color="#226b3c")
    ax[0].set_title(f"Per-season (max R²_corr={res[f'gated>={thr}px']['per_season']['R2_corr']:.2f}, ρ={res[f'gated>={thr}px']['per_season']['Spearman']:.2f})\nStrict June→Oct, n={len(g['y_true'])}")
    ax[0].set_xlabel("Measured Oct biomass (g)"); ax[0].set_ylabel("Predicted (relative)"); ax[0].grid(alpha=.25)
    ax[1].scatter(g["y_true"],g["y_pred_train_std"],s=52,alpha=.8,edgecolors="#14201a",linewidths=.4,color="#2f6fb0")
    mx=max(g["y_true"]); ax[1].plot([0,mx],[0,mx],"k--",lw=1)
    ax[1].set_title(f"Train-std deployable (R²_corr={res[f'gated>={thr}px']['train_std']['R2_corr']:.2f}, RMSE={res[f'gated>={thr}px']['train_std']['RMSE_g']:.2f} g)\ncalibrated grams")
    ax[1].set_xlabel("Measured Oct biomass (g)"); ax[1].set_ylabel("Predicted (g)"); ax[1].grid(alpha=.25)
    plt.tight_layout(); plt.savefig(OUT/"strict_model_figure.png",dpi=150); plt.close()
    print(f"\nSaved strict_metrics.json, strict_gated_predictions.csv, strict_model_figure.png -> {OUT}")

def train(thr=DEFAULT_THR):
    Xj,yj,cj,*_,names=load(); jm=cj>=thr
    sc=StandardScaler().fit(Xj[jm]); ms=ens_fit(sc.transform(Xj[jm]),yj[jm])
    joblib.dump(dict(scaler=sc,models=ms,feature_names=names,area_thr=thr,mode="train_std"),OUT/"kura_strict_model.joblib")
    print(f"Saved deployable strict model (train on {jm.sum()} June plots, gate {thr}px) -> {OUT/'kura_strict_model.joblib'}")

def predict(plotp,cubep,outp,thr=DEFAULT_THR):
    b=joblib.load(OUT/"kura_strict_model.joblib")
    P=pd.read_parquet(plotp) if str(plotp).endswith(".parquet") else pd.read_csv(plotp)
    if "plot_num" not in P and "Plot_Number" in P: P=P.rename(columns={"Plot_Number":"plot_num"})
    C=pd.read_parquet(cubep) if str(cubep).endswith(".parquet") else pd.read_csv(cubep)
    X,names=build_features(P,C); X=pd.DataFrame(X,columns=names)[b["feature_names"]].values
    cov=P["plant_area_mean"].fillna(0).values; keep=cov>=b["area_thr"]
    pred=ens_pred(b["models"],b["scaler"].transform(X))
    out=P[["plot_num"]].copy(); out["predicted_biomass_g"]=pred
    out["reliable_canopy"]=keep
    out.to_csv(outp,index=False)
    print(f"Wrote {len(out)} predictions ({keep.sum()} above canopy detection limit) -> {outp}")

if __name__=="__main__":
    mode=sys.argv[1] if len(sys.argv)>1 else "eval"
    if mode=="eval": evaluate()
    elif mode=="train": train(int(sys.argv[2]) if len(sys.argv)>2 else DEFAULT_THR)
    elif mode=="predict": predict(sys.argv[2],sys.argv[3],sys.argv[4],int(sys.argv[5]) if len(sys.argv)>5 else DEFAULT_THR)
    else: print("modes: eval | train [THR] | predict PLOT CUBE OUT [THR]")
