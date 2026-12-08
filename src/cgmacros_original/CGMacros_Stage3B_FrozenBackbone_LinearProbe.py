
from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd
from PIL import Image

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import Ridge
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold, GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import pearsonr, spearmanr

OUTCOME="PPGR_primary_raw"
LOGGED=["Calories","Carbs","Protein","Fat"]
PROBE=["probe_Calories","probe_Carbs","probe_Protein","probe_Fat"]

CONTEXT_NUM=[
    "Libre_baseline","Age","BMI","A1c PDL (Lab)",
    "meal_hour_sin","meal_hour_cos"
]
CONTEXT_CAT=["meal_type_norm","Gender"]

RIDGE_ALPHAS=[0.1,1.0,10.0,100.0,1000.0,10000.0]

class ImgDS(Dataset):
    def __init__(self,df,tfm):
        self.df=df.reset_index(drop=True)
        self.tfm=tfm
    def __len__(self): return len(self.df)
    def __getitem__(self,i):
        p=Path(self.df.iloc[i]["image_resolved_path"])
        x=self.tfm(Image.open(p).convert("RGB"))
        return x,i

def test_transform():
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
    ])

def load_backbone(model_path,device):
    m=models.resnet50(weights=None)
    m.fc=nn.Linear(m.fc.in_features,4)
    try:
        state=torch.load(model_path,map_location="cpu",weights_only=True)
    except TypeError:
        state=torch.load(model_path,map_location="cpu")
    m.load_state_dict(state)
    m.fc=nn.Identity()
    m=m.to(device)
    m.eval()
    return m

def extract_embeddings(d,model_path,device,batch_size,workers,cache_path):
    if cache_path.exists():
        obj=np.load(cache_path)
        X=obj["embeddings"]
        if X.shape!=(len(d),2048):
            raise RuntimeError(f"Cached embedding shape mismatch: {X.shape}")
        print("Loaded cached embeddings:",X.shape)
        return X

    model=load_backbone(model_path,device)
    ds=ImgDS(d,test_transform())
    dl=DataLoader(ds,batch_size=batch_size,shuffle=False,num_workers=workers)

    X=np.zeros((len(d),2048),dtype=np.float32)
    with torch.no_grad():
        for xb,idx in dl:
            feat=model(xb.to(device)).detach().cpu().numpy().astype(np.float32)
            X[idx.numpy()]=feat
    np.savez_compressed(cache_path,embeddings=X)
    print("Extracted and cached embeddings:",X.shape)
    return X

def ridge_pipe(alpha):
    return Pipeline([
        ("scale",StandardScaler()),
        ("ridge",Ridge(alpha=alpha,solver="lsqr"))
    ])

def select_alpha(X,y,groups,n_splits):
    best_alpha=None
    best_rmse=np.inf
    cv=GroupKFold(n_splits=n_splits)
    for alpha in RIDGE_ALPHAS:
        sqerr=[]
        nall=0
        for tr,va in cv.split(X,y,groups):
            m=ridge_pipe(alpha)
            m.fit(X[tr],y[tr])
            p=m.predict(X[va])
            sqerr.append(np.sum((y[va]-p)**2))
            nall+=len(va)
        rmse=float(np.sqrt(np.sum(sqerr)/nall))
        if rmse<best_rmse:
            best_rmse=rmse
            best_alpha=alpha
    return float(best_alpha),float(best_rmse)

def honest_crossfit_probe(X,y,groups):
    """
    Generate outer-training probe features with nested participant-level logic:
    each held-out inner fold gets predictions from a model whose alpha was
    selected using only that inner fold's training participants.
    """
    out=np.full(len(y),np.nan,float)
    outer_inner=GroupKFold(n_splits=4)
    records=[]

    for k,(tr,va) in enumerate(outer_inner.split(X,y,groups),1):
        gtr=groups[tr]
        alpha,score=select_alpha(X[tr],y[tr],gtr,n_splits=3)
        m=ridge_pipe(alpha)
        m.fit(X[tr],y[tr])
        out[va]=m.predict(X[va])
        records.append({
            "crossfit_fold":k,
            "selected_alpha":alpha,
            "inner_selection_RMSE":score
        })

    if np.isnan(out).any():
        raise RuntimeError("Nested cross-fitted probe predictions contain missing values.")
    return out,records

def fit_outer_test_probe(Xtr,ytr,gtr,Xte):
    alpha,score=select_alpha(Xtr,ytr,gtr,n_splits=4)
    m=ridge_pipe(alpha)
    m.fit(Xtr,ytr)
    return m.predict(Xte),alpha,score

def metrics(y,p):
    y=np.asarray(y,float); p=np.asarray(p,float)
    slope,intercept=np.polyfit(p,y,1) if np.std(p)>0 else (np.nan,np.nan)
    return {
        "RMSE":float(np.sqrt(mean_squared_error(y,p))),
        "MAE":float(mean_absolute_error(y,p)),
        "R2":float(r2_score(y,p)),
        "Pearson_r":float(pearsonr(y,p).statistic) if np.std(y)>0 and np.std(p)>0 else np.nan,
        "calibration_slope":float(slope),
        "calibration_intercept":float(intercept),
    }

def agreement(y,p):
    y=np.asarray(y,float); p=np.asarray(p,float)
    return {
        "RMSE_discrepancy":float(np.sqrt(mean_squared_error(y,p))),
        "MAE_discrepancy":float(mean_absolute_error(y,p)),
        "mean_bias_pred_minus_logged":float(np.mean(p-y)),
        "Pearson_r":float(pearsonr(y,p).statistic) if np.std(y)>0 and np.std(p)>0 else np.nan,
        "Spearman_rho":float(spearmanr(y,p).statistic) if np.std(y)>0 and np.std(p)>0 else np.nan,
    }

def make_rf(num_cols,seed):
    prep=ColumnTransformer([
        ("num","passthrough",num_cols),
        ("cat",OneHotEncoder(handle_unknown="ignore",sparse_output=False),CONTEXT_CAT),
    ],remainder="drop")
    pipe=Pipeline([
        ("prep",prep),
        ("model",RandomForestRegressor(
            n_estimators=400,random_state=seed,n_jobs=-1
        ))
    ])
    grid={
        "model__min_samples_leaf":[2,5,10],
        "model__max_features":[0.5,1.0],
    }
    return pipe,grid

def fit_downstream_rf(train,test,seed):
    num_cols=CONTEXT_NUM+PROBE
    Xtr=train[num_cols+CONTEXT_CAT]
    Xte=test[num_cols+CONTEXT_CAT]
    ytr=train[OUTCOME].to_numpy(float)
    groups=train["participant"].astype(str).to_numpy()

    pipe,grid=make_rf(num_cols,seed)
    gs=GridSearchCV(
        pipe,grid,
        scoring="neg_root_mean_squared_error",
        cv=GroupKFold(n_splits=4),
        n_jobs=-1,
        refit=True
    )
    gs.fit(Xtr,ytr,groups=groups)
    return gs.predict(Xte),gs.best_params_,float(-gs.best_score_)

def participant_bootstrap(wide,n_boot,seed):
    pids=np.array(sorted(wide["participant"].unique()))
    by_pid={pid:wide.index[wide["participant"]==pid].to_numpy() for pid in pids}
    rng=np.random.default_rng(seed)
    rows=[]
    for b in range(n_boot):
        sampled=rng.choice(pids,size=len(pids),replace=True)
        idx=np.concatenate([by_pid[p] for p in sampled])
        z=wide.loc[idx]
        y=z["observed_PPGR"].to_numpy(float)

        ml=metrics(y,z["rf_context_plus_logged"])
        mr=metrics(y,z["rf_context_plus_image"])
        mp=metrics(y,z["rf_context_plus_probe"])

        raw_penalty=mr["RMSE"]-ml["RMSE"]
        probe_penalty=mp["RMSE"]-ml["RMSE"]
        rescue=mr["RMSE"]-mp["RMSE"]

        rows.append({
            "replicate":b,
            "probe_penalty_vs_logged":probe_penalty,
            "RMSE_improvement_probe_vs_raw_image":rescue,
            "fraction_raw_image_penalty_recovered":
                rescue/raw_penalty if raw_penalty!=0 else np.nan
        })
    return pd.DataFrame(rows)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",default=r"D:\DigitalDiet\Nutrition5k\raw\CGMacros")
    ap.add_argument("--nutrition5k-root",default=r"D:\DigitalDiet\Nutrition5k")
    ap.add_argument("--device",default="cpu",choices=["cpu","cuda","auto","dml"])
    ap.add_argument("--batch-size",type=int,default=16)
    ap.add_argument("--workers",type=int,default=0)
    ap.add_argument("--seed",type=int,default=20260927)
    ap.add_argument("--n-boot",type=int,default=5000)
    args=ap.parse_args()

    root=Path(args.root)
    n5k=Path(args.nutrition5k_root)

    data_path=root/"CGMacros_Stage1B_ImageNutrition"/"image_nutrition_predictions_1378.csv"
    fold_path=root/"CGMacros_Stage1A_Logged_Benchmark"/"FROZEN_OUTER_FOLD_ASSIGNMENT.csv"
    old_path=root/"CGMacros_Stage1C_Logged_vs_Image_PPGR"/"paired_OOF_predictions_1378.csv"
    model_path=n5k/"Stage1_1"/"FINAL_TEST"/"final_model.pt"

    for p in [data_path,fold_path,old_path,model_path]:
        if not p.exists():
            raise FileNotFoundError(p)

    outdir=root/"CGMacros_Stage3B_FrozenBackbone_LinearProbe"
    outdir.mkdir(parents=True,exist_ok=True)
    cache_path=outdir/"resnet50_penultimate_embeddings_1378.npz"

    d=pd.read_csv(data_path,low_memory=False).reset_index(drop=True)
    folds=pd.read_csv(fold_path,low_memory=False)
    old=pd.read_csv(old_path,low_memory=False)

    d["timestamp"]=pd.to_datetime(d["timestamp"],errors="coerce").astype(str)
    folds["timestamp"]=pd.to_datetime(folds["timestamp"],errors="coerce").astype(str)
    old["timestamp"]=pd.to_datetime(old["timestamp"],errors="coerce").astype(str)

    d=d.merge(
        folds[["participant","timestamp","outer_fold"]],
        on=["participant","timestamp"],how="left",validate="one_to_one"
    )

    if len(d)!=1378 or d["participant"].nunique()!=45:
        raise RuntimeError("Unexpected frozen cohort.")
    if d["outer_fold"].isna().any():
        raise RuntimeError("Missing outer-fold assignments.")

    if args.device=="auto":
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif args.device=="cpu":
        device=torch.device("cpu")
    elif args.device=="cuda":
        device=torch.device("cuda")
    else:
        import torch_directml
        device=torch_directml.device()

    embeddings=extract_embeddings(
        d,model_path,device,args.batch_size,args.workers,cache_path
    )

    probe_test_rows=[]
    ppgr_rows=[]
    probe_hyper=[]
    rf_hyper=[]

    outer_fold_arr=d["outer_fold"].astype(int).to_numpy()

    for fold in sorted(np.unique(outer_fold_arr)):
        tr_idx=np.where(outer_fold_arr!=fold)[0]
        te_idx=np.where(outer_fold_arr==fold)[0]

        tr=d.iloc[tr_idx].copy().reset_index(drop=True)
        te=d.iloc[te_idx].copy().reset_index(drop=True)
        Xtr=embeddings[tr_idx]
        Xte=embeddings[te_idx]
        groups=tr["participant"].astype(str).to_numpy()

        if set(tr["participant"]) & set(te["participant"]):
            raise RuntimeError(f"Participant leakage in fold {fold}")

        print(
            f"OUTER FOLD {fold}: train={len(tr)}, test={len(te)}, "
            f"train participants={tr['participant'].nunique()}, "
            f"test participants={te['participant'].nunique()}"
        )

        tr_probe=np.zeros((len(tr),4),float)
        te_probe=np.zeros((len(te),4),float)

        for j,target in enumerate(LOGGED):
            ytr=tr[target].to_numpy(float)

            tr_pred,cf_records=honest_crossfit_probe(Xtr,ytr,groups)
            te_pred,alpha,score=fit_outer_test_probe(Xtr,ytr,groups,Xte)

            tr_probe[:,j]=tr_pred
            te_probe[:,j]=te_pred

            for rec in cf_records:
                probe_hyper.append({
                    "outer_fold":int(fold),
                    "target":target,
                    "phase":"outer_train_nested_crossfit",
                    **rec
                })
            probe_hyper.append({
                "outer_fold":int(fold),
                "target":target,
                "phase":"outer_test_fit",
                "crossfit_fold":np.nan,
                "selected_alpha":alpha,
                "inner_selection_RMSE":score
            })

        tr_probe=np.maximum(tr_probe,0.0)
        te_probe=np.maximum(te_probe,0.0)

        for j,c in enumerate(PROBE):
            tr[c]=tr_probe[:,j]
            te[c]=te_probe[:,j]

        for i,r in te.iterrows():
            probe_test_rows.append({
                "participant":r["participant"],
                "timestamp":r["timestamp"],
                "outer_fold":int(fold),
                **{LOGGED[j]:float(r[LOGGED[j]]) for j in range(4)},
                **{PROBE[j]:float(r[PROBE[j]]) for j in range(4)},
            })

        pp, best, inner_rmse=fit_downstream_rf(tr,te,args.seed+int(fold))
        rf_hyper.append({
            "outer_fold":int(fold),
            "inner_best_RMSE":inner_rmse,
            "best_params_json":json.dumps(best,sort_keys=True)
        })

        for i,r in te.iterrows():
            ppgr_rows.append({
                "participant":r["participant"],
                "timestamp":r["timestamp"],
                "outer_fold":int(fold),
                "observed_PPGR":float(r[OUTCOME]),
                "rf_context_plus_probe":float(pp[i])
            })

    probe_test=pd.DataFrame(probe_test_rows)
    ppgr=pd.DataFrame(ppgr_rows)

    nutrient_results={}
    for j,target in enumerate(LOGGED):
        nutrient_results[target]=agreement(
            probe_test[target],probe_test[PROBE[j]]
        )

    keep=[
        "participant","timestamp","outer_fold","observed_PPGR",
        "rf_context_plus_logged","rf_context_plus_image"
    ]
    wide=old[keep].merge(
        ppgr,
        on=["participant","timestamp","outer_fold","observed_PPGR"],
        how="inner",validate="one_to_one"
    )
    if len(wide)!=1378:
        raise RuntimeError(f"Paired PPGR rows={len(wide)}, expected 1378.")

    y=wide["observed_PPGR"].to_numpy(float)
    m_logged=metrics(y,wide["rf_context_plus_logged"])
    m_raw=metrics(y,wide["rf_context_plus_image"])
    m_probe=metrics(y,wide["rf_context_plus_probe"])

    raw_penalty=m_raw["RMSE"]-m_logged["RMSE"]
    probe_penalty=m_probe["RMSE"]-m_logged["RMSE"]
    rescue=m_raw["RMSE"]-m_probe["RMSE"]

    boot=participant_bootstrap(wide,args.n_boot,args.seed)

    probe_test.to_csv(outdir/"outer_test_probe_nutrition_predictions.csv",index=False)
    wide.to_csv(outdir/"paired_PPGR_OOF_predictions.csv",index=False)
    pd.DataFrame(probe_hyper).to_csv(outdir/"probe_hyperparameters.csv",index=False)
    pd.DataFrame(rf_hyper).to_csv(outdir/"downstream_RF_hyperparameters.csv",index=False)
    boot.to_csv(outdir/"participant_cluster_bootstrap_draws.csv",index=False)

    key={
        "n_meals":1378,
        "n_participants":45,
        "method":"Leakage-safe target-domain linear probe on frozen Nutrition5k ResNet50 penultimate embeddings.",
        "representation":"Frozen 2048-d ResNet50 penultimate features; no CNN weights updated.",
        "outer_train_rule":"Each outer-training meal's probe nutrient features are generated by nested participant-level cross-fitting.",
        "outer_test_rule":"Held-out participants never contribute labels to probe training or PPGR fitting.",
        "nutrient_agreement_outer_test":nutrient_results,
        "PPGR":{
            "logged":m_logged,
            "raw_zero_shot_image_head":m_raw,
            "frozen_backbone_linear_probe":m_probe,
            "raw_image_penalty_vs_logged_RMSE":raw_penalty,
            "probe_penalty_vs_logged_RMSE":probe_penalty,
            "probe_penalty_vs_logged_95CI":[
                float(boot["probe_penalty_vs_logged"].quantile(.025)),
                float(boot["probe_penalty_vs_logged"].quantile(.975))
            ],
            "RMSE_improvement_probe_vs_raw_image":rescue,
            "RMSE_improvement_probe_vs_raw_image_95CI":[
                float(boot["RMSE_improvement_probe_vs_raw_image"].quantile(.025)),
                float(boot["RMSE_improvement_probe_vs_raw_image"].quantile(.975))
            ],
            "fraction_raw_image_penalty_recovered":
                rescue/raw_penalty if raw_penalty!=0 else np.nan,
            "fraction_recovered_95CI":[
                float(boot["fraction_raw_image_penalty_recovered"].quantile(.025)),
                float(boot["fraction_raw_image_penalty_recovered"].quantile(.975))
            ]
        }
    }

    (outdir/"stage3B_results.json").write_text(
        json.dumps(key,indent=2,ensure_ascii=False),encoding="utf-8"
    )

    print("\nSTAGE 3B RESULTS")
    print(json.dumps(key,indent=2,ensure_ascii=False))
    print("\nWrote:",outdir)

if __name__=="__main__":
    main()
