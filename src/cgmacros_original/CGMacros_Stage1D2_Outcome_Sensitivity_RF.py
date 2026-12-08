
from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupKFold, GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import pearsonr

CONTEXT_NUM=[
    "Libre_baseline",
    "Age",
    "BMI",
    "A1c PDL (Lab)",
    "meal_hour_sin",
    "meal_hour_cos",
]
CONTEXT_CAT=[
    "meal_type_norm",
    "Gender",
]
LOGGED=[
    "Calories","Carbs","Protein","Fat"
]
IMAGE=[
    "image_pred_Calories","image_pred_Carbs","image_pred_Protein","image_pred_Fat"
]

def as_bool(s):
    if pd.api.types.is_bool_dtype(s):
        return s.fillna(False)
    return s.astype(str).str.strip().str.lower().isin(["true","1","yes","y"])

def metrics(y,p):
    y=np.asarray(y,float); p=np.asarray(p,float)
    slope,intercept=np.polyfit(p,y,1) if np.std(p)>0 else (np.nan,np.nan)
    return {
        "RMSE":float(np.sqrt(mean_squared_error(y,p))),
        "MAE":float(mean_absolute_error(y,p)),
        "R2":float(r2_score(y,p)),
        "Pearson_r":float(pearsonr(y,p).statistic) if np.std(y)>0 and np.std(p)>0 else np.nan,
        "calibration_slope":float(slope),
        "calibration_intercept":float(intercept)
    }

def make_rf(num_cols,cat_cols,seed):
    prep=ColumnTransformer([
        ("num","passthrough",num_cols),
        ("cat",OneHotEncoder(handle_unknown="ignore",sparse_output=False),cat_cols)
    ],remainder="drop")
    pipe=Pipeline([
        ("prep",prep),
        ("model",RandomForestRegressor(
            n_estimators=400,
            random_state=seed,
            n_jobs=-1
        ))
    ])
    grid={
        "model__min_samples_leaf":[2,5,10],
        "model__max_features":[0.5,1.0]
    }
    return pipe,grid

def fit_predict(train,test,outcome,feature_mode,seed):
    if feature_mode=="context":
        num_cols=CONTEXT_NUM
    elif feature_mode=="logged":
        num_cols=CONTEXT_NUM+LOGGED
    elif feature_mode=="image":
        num_cols=CONTEXT_NUM+IMAGE
    else:
        raise ValueError(feature_mode)
    cat_cols=CONTEXT_CAT

    Xtr=train[num_cols+cat_cols]
    Xte=test[num_cols+cat_cols]
    ytr=train[outcome].to_numpy(float)
    groups=train["participant"].astype(str).to_numpy()

    pipe,grid=make_rf(num_cols,cat_cols,seed)
    inner=GroupKFold(n_splits=4)
    search=GridSearchCV(
        pipe,grid,
        scoring="neg_root_mean_squared_error",
        cv=inner,
        n_jobs=-1,
        refit=True
    )
    search.fit(Xtr,ytr,groups=groups)
    pred=search.predict(Xte)
    return pred,search.best_params_,float(-search.best_score_)

def participant_bootstrap(wide,n_boot,seed):
    pids=np.array(sorted(wide["participant"].unique()))
    by_pid={pid:wide.index[wide["participant"]==pid].to_numpy() for pid in pids}
    rng=np.random.default_rng(seed)
    rows=[]
    for b in range(n_boot):
        sampled=rng.choice(pids,size=len(pids),replace=True)
        idx=np.concatenate([by_pid[p] for p in sampled])
        z=wide.loc[idx]
        y=z["observed"].to_numpy(float)

        mc=metrics(y,z["context"].to_numpy(float))
        ml=metrics(y,z["logged"].to_numpy(float))
        mi=metrics(y,z["image"].to_numpy(float))

        rows.append({
            "replicate":b,
            "delta_RMSE_image_minus_logged":mi["RMSE"]-ml["RMSE"],
            "delta_MAE_image_minus_logged":mi["MAE"]-ml["MAE"],
            "delta_RMSE_image_minus_context":mi["RMSE"]-mc["RMSE"]
        })
    return pd.DataFrame(rows)

def run_analysis(d,folds,name,outcome,mask,n_boot,seed,outdir):
    z=d.loc[mask].copy()
    z=z.merge(
        folds[["participant","timestamp","outer_fold"]],
        on=["participant","timestamp"],
        how="left",
        validate="one_to_one"
    )
    if z["outer_fold"].isna().any():
        raise RuntimeError(f"{name}: missing frozen outer fold assignment.")

    required=[outcome,"participant","outer_fold"]+CONTEXT_NUM+CONTEXT_CAT+LOGGED+IMAGE
    if z[required].isna().any().any():
        bad=z[required].isna().sum()
        raise RuntimeError(f"{name}: missing required values:\n{bad[bad>0]}")

    pred_rows=[]
    hyper_rows=[]
    for fold in sorted(z["outer_fold"].astype(int).unique()):
        tr=z[z["outer_fold"].astype(int)!=fold].copy()
        te=z[z["outer_fold"].astype(int)==fold].copy()

        if set(tr["participant"]) & set(te["participant"]):
            raise RuntimeError(f"{name} fold {fold}: participant leakage.")

        print(
            f"{name} | FOLD {fold}: train={len(tr)}, test={len(te)}, "
            f"train participants={tr['participant'].nunique()}, "
            f"test participants={te['participant'].nunique()}"
        )

        for mode in ["context","logged","image"]:
            pred,best,inner_rmse=fit_predict(
                tr,te,outcome,mode,seed+fold
            )
            hyper_rows.append({
                "analysis":name,
                "outer_fold":int(fold),
                "feature_mode":mode,
                "inner_best_RMSE":inner_rmse,
                "best_params_json":json.dumps(best,sort_keys=True)
            })
            for j,(_,r) in enumerate(te.iterrows()):
                pred_rows.append({
                    "analysis":name,
                    "participant":r["participant"],
                    "timestamp":r["timestamp"],
                    "outer_fold":int(fold),
                    "feature_mode":mode,
                    "observed":float(r[outcome]),
                    "predicted":float(pred[j])
                })

    pred=pd.DataFrame(pred_rows)
    wide=pred.pivot_table(
        index=["analysis","participant","timestamp","outer_fold","observed"],
        columns="feature_mode",
        values="predicted"
    ).reset_index()

    if len(wide)!=len(z):
        raise RuntimeError(f"{name}: paired OOF rows={len(wide)}, expected {len(z)}")

    y=wide["observed"].to_numpy(float)
    mc=metrics(y,wide["context"])
    ml=metrics(y,wide["logged"])
    mi=metrics(y,wide["image"])

    boot=participant_bootstrap(wide,n_boot,seed)
    boot.to_csv(outdir/f"bootstrap_{name}.csv",index=False)
    pred.to_csv(outdir/f"OOF_predictions_{name}.csv",index=False)

    result={
        "outcome_column":outcome,
        "n_meals":int(len(wide)),
        "n_participants":int(wide["participant"].nunique()),
        "context_only":mc,
        "context_plus_logged":ml,
        "context_plus_image":mi,
        "delta_RMSE_image_minus_logged":mi["RMSE"]-ml["RMSE"],
        "delta_RMSE_image_minus_logged_95CI":[
            float(boot["delta_RMSE_image_minus_logged"].quantile(.025)),
            float(boot["delta_RMSE_image_minus_logged"].quantile(.975))
        ],
        "delta_MAE_image_minus_logged":mi["MAE"]-ml["MAE"],
        "delta_MAE_image_minus_logged_95CI":[
            float(boot["delta_MAE_image_minus_logged"].quantile(.025)),
            float(boot["delta_MAE_image_minus_logged"].quantile(.975))
        ],
        "delta_RMSE_image_minus_context":mi["RMSE"]-mc["RMSE"],
        "delta_RMSE_image_minus_context_95CI":[
            float(boot["delta_RMSE_image_minus_context"].quantile(.025)),
            float(boot["delta_RMSE_image_minus_context"].quantile(.975))
        ]
    }
    return result,pd.DataFrame(hyper_rows)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",default=r"D:\DigitalDiet\Nutrition5k\raw\CGMacros")
    ap.add_argument("--n-boot",type=int,default=5000)
    ap.add_argument("--seed",type=int,default=20260927)
    args=ap.parse_args()

    root=Path(args.root)
    data_path=root/"CGMacros_Stage1B_ImageNutrition"/"image_nutrition_predictions_1378.csv"
    fold_path=root/"CGMacros_Stage1A_Logged_Benchmark"/"FROZEN_OUTER_FOLD_ASSIGNMENT.csv"

    for p in [data_path,fold_path]:
        if not p.exists():
            raise FileNotFoundError(p)

    d=pd.read_csv(data_path,low_memory=False)
    folds=pd.read_csv(fold_path,low_memory=False)

    d["timestamp"]=pd.to_datetime(d["timestamp"],errors="coerce").astype(str)
    folds["timestamp"]=pd.to_datetime(folds["timestamp"],errors="coerce").astype(str)

    if len(d)!=1378 or d["participant"].nunique()!=45:
        raise RuntimeError(f"Unexpected frozen cohort: n={len(d)}, participants={d['participant'].nunique()}")

    # Resolve Dexcom availability
    if "paired_dexcom_available" not in d.columns:
        raise RuntimeError("paired_dexcom_available is missing from Stage1B data.")

    analyses=[
        (
            "libre_sqrt_positive_iAUC",
            "PPGR_sqrt_sensitivity",
            pd.Series(True,index=d.index)
        ),
        (
            "libre_signed_iAUC",
            "PPGR_signed_sensitivity",
            pd.Series(True,index=d.index)
        ),
        (
            "dexcom_positive_iAUC",
            "Dexcom_iAUC0_120_positive",
            as_bool(d["paired_dexcom_available"])
        )
    ]

    outdir=root/"CGMacros_Stage1D2_Outcome_Sensitivity"
    outdir.mkdir(parents=True,exist_ok=True)

    results={}
    all_hyper=[]

    for i,(name,outcome,mask) in enumerate(analyses):
        if outcome not in d.columns:
            raise RuntimeError(f"Missing outcome column: {outcome}")
        res,hp=run_analysis(
            d,folds,name,outcome,mask,args.n_boot,args.seed+i*1000,outdir
        )
        results[name]=res
        all_hyper.append(hp)

    pd.concat(all_hyper,ignore_index=True).to_csv(
        outdir/"inner_cv_hyperparameters_all_outcomes.csv",index=False
    )

    (outdir/"stage1D2_results.json").write_text(
        json.dumps(results,indent=2,ensure_ascii=False),encoding="utf-8"
    )

    compact={
        k:{
            "n_meals":v["n_meals"],
            "n_participants":v["n_participants"],
            "delta_RMSE_image_minus_logged":v["delta_RMSE_image_minus_logged"],
            "delta_RMSE_95CI":v["delta_RMSE_image_minus_logged_95CI"],
            "delta_RMSE_image_minus_context":v["delta_RMSE_image_minus_context"],
            "delta_RMSE_image_minus_context_95CI":v["delta_RMSE_image_minus_context_95CI"]
        }
        for k,v in results.items()
    }
    print(json.dumps(compact,indent=2,ensure_ascii=False))
    print("\nWrote:",outdir)

if __name__=="__main__":
    main()
