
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

OUTCOME="PPGR_primary_raw"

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
WEARABLE=[
    "wear_HR_mean_pre60",
    "wear_HR_sd_pre60",
    "wear_activity_kcal_sum_pre60",
]

def participant_csv(root,pid):
    hits=list((root/pid).glob("*.csv"))
    if len(hits)!=1:
        raise RuntimeError(f"{pid}: expected exactly one CSV, found {len(hits)}")
    return hits[0]

def derive_wearables(root,d):
    rows=[]
    cache={}
    for i,r in d.iterrows():
        pid=r["participant"]
        t0=pd.to_datetime(r["timestamp"],errors="coerce")
        if pid not in cache:
            raw=pd.read_csv(participant_csv(root,pid),encoding="utf-8-sig",low_memory=False)
            raw.columns=[str(c).strip() for c in raw.columns]
            raw["Timestamp"]=pd.to_datetime(raw["Timestamp"],errors="coerce")
            for c in ["HR","Calories (Activity)"]:
                if c in raw.columns:
                    raw[c]=pd.to_numeric(raw[c],errors="coerce")
            cache[pid]=raw.sort_values("Timestamp")
        raw=cache[pid]

        w=raw[(raw["Timestamp"]>=t0-pd.Timedelta(minutes=60)) &
              (raw["Timestamp"]<=t0-pd.Timedelta(minutes=1))].copy()

        hr=pd.to_numeric(w["HR"],errors="coerce") if "HR" in w.columns else pd.Series(dtype=float)
        act=pd.to_numeric(w["Calories (Activity)"],errors="coerce") if "Calories (Activity)" in w.columns else pd.Series(dtype=float)

        rows.append({
            "row_index":i,
            "wear_HR_n_pre60":int(hr.notna().sum()),
            "wear_HR_mean_pre60":float(hr.mean()) if hr.notna().any() else np.nan,
            "wear_HR_sd_pre60":float(hr.std(ddof=1)) if hr.notna().sum()>=2 else np.nan,
            "wear_activity_n_pre60":int(act.notna().sum()),
            "wear_activity_kcal_sum_pre60":float(act.sum()) if act.notna().any() else np.nan,
        })
    return pd.DataFrame(rows)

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

def feature_columns(mode):
    if mode=="context":
        return CONTEXT_NUM, CONTEXT_CAT
    if mode=="context_wearable":
        return CONTEXT_NUM+WEARABLE, CONTEXT_CAT
    if mode=="logged":
        return CONTEXT_NUM+LOGGED, CONTEXT_CAT
    if mode=="logged_wearable":
        return CONTEXT_NUM+LOGGED+WEARABLE, CONTEXT_CAT
    if mode=="image":
        return CONTEXT_NUM+IMAGE, CONTEXT_CAT
    if mode=="image_wearable":
        return CONTEXT_NUM+IMAGE+WEARABLE, CONTEXT_CAT
    raise ValueError(mode)

def make_rf(num_cols,cat_cols,seed):
    prep=ColumnTransformer([
        ("num","passthrough",num_cols),
        ("cat",OneHotEncoder(handle_unknown="ignore",sparse_output=False),cat_cols),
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
        "model__max_features":[0.5,1.0],
    }
    return pipe,grid

def fit_predict(train,test,mode,seed):
    num_cols,cat_cols=feature_columns(mode)
    Xtr=train[num_cols+cat_cols]
    Xte=test[num_cols+cat_cols]
    ytr=train[OUTCOME].to_numpy(float)
    groups=train["participant"].astype(str).to_numpy()

    pipe,grid=make_rf(num_cols,cat_cols,seed)
    search=GridSearchCV(
        pipe,grid,
        scoring="neg_root_mean_squared_error",
        cv=GroupKFold(n_splits=4),
        n_jobs=-1,
        refit=True
    )
    search.fit(Xtr,ytr,groups=groups)
    return search.predict(Xte),search.best_params_,float(-search.best_score_)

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

        m={mode:metrics(y,z[mode].to_numpy(float)) for mode in [
            "context","context_wearable","logged","logged_wearable","image","image_wearable"
        ]}

        penalty_no_wear=m["image"]["RMSE"]-m["logged"]["RMSE"]
        penalty_with_wear=m["image_wearable"]["RMSE"]-m["logged_wearable"]["RMSE"]
        logged_gain=m["logged"]["RMSE"]-m["logged_wearable"]["RMSE"]
        image_gain=m["image"]["RMSE"]-m["image_wearable"]["RMSE"]

        rows.append({
            "replicate":b,
            "delta_RMSE_image_minus_logged_no_wear":penalty_no_wear,
            "delta_RMSE_image_minus_logged_with_wear":penalty_with_wear,
            "wearable_gain_RMSE_logged":logged_gain,
            "wearable_gain_RMSE_image":image_gain,
            "wearable_gain_RMSE_context":m["context"]["RMSE"]-m["context_wearable"]["RMSE"],
            "image_penalty_reduction_by_wearable":penalty_no_wear-penalty_with_wear,
            "rescue_fraction_of_image_penalty":
                (penalty_no_wear-penalty_with_wear)/penalty_no_wear if penalty_no_wear!=0 else np.nan
        })
    return pd.DataFrame(rows)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",default=r"D:\DigitalDiet\Nutrition5k\raw\CGMacros")
    ap.add_argument("--seed",type=int,default=20260927)
    ap.add_argument("--n-boot",type=int,default=5000)
    args=ap.parse_args()

    root=Path(args.root)
    data_path=root/"CGMacros_Stage1B_ImageNutrition"/"image_nutrition_predictions_1378.csv"
    fold_path=root/"CGMacros_Stage1A_Logged_Benchmark"/"FROZEN_OUTER_FOLD_ASSIGNMENT.csv"

    for p in [data_path,fold_path]:
        if not p.exists():
            raise FileNotFoundError(p)

    d=pd.read_csv(data_path,low_memory=False)
    folds=pd.read_csv(fold_path,low_memory=False)

    if len(d)!=1378 or d["participant"].nunique()!=45:
        raise RuntimeError(f"Unexpected frozen primary cohort: n={len(d)}, participants={d['participant'].nunique()}")

    d=d.reset_index(drop=True)
    d["timestamp"]=pd.to_datetime(d["timestamp"],errors="coerce")
    folds["timestamp"]=pd.to_datetime(folds["timestamp"],errors="coerce")

    # Derive simple pre-meal wearable summaries from the released 1-min series.
    w=derive_wearables(root,d)
    d=d.merge(w,on="row_index",how="left",validate="one_to_one")

    # Frozen wearable completeness rule: >=50 of 60 released minute-level values for BOTH HR and activity calories.
    d["wearable_complete_primary"]=(
        (d["wear_HR_n_pre60"]>=50)
        & (d["wear_activity_n_pre60"]>=50)
        & d[WEARABLE].notna().all(axis=1)
    )

    # Freeze to wearable-complete cohort.
    z=d[d["wearable_complete_primary"]].copy()

    z=z.merge(
        folds[["participant","timestamp","outer_fold"]],
        on=["participant","timestamp"],
        how="left",
        validate="one_to_one"
    )

    if z["outer_fold"].isna().any():
        raise RuntimeError("Some wearable-complete meals did not match frozen outer folds.")

    required=[OUTCOME,"participant","outer_fold"]+CONTEXT_NUM+CONTEXT_CAT+LOGGED+IMAGE+WEARABLE
    if z[required].isna().any().any():
        bad=z[required].isna().sum()
        raise RuntimeError("Missing required Stage2A values:\n"+str(bad[bad>0]))

    print(f"Wearable-complete cohort: {len(z)} meals, {z['participant'].nunique()} participants")

    modes=["context","context_wearable","logged","logged_wearable","image","image_wearable"]
    pred_rows=[]
    hyper_rows=[]

    for fold in sorted(z["outer_fold"].astype(int).unique()):
        tr=z[z["outer_fold"].astype(int)!=fold].copy()
        te=z[z["outer_fold"].astype(int)==fold].copy()

        if set(tr["participant"]) & set(te["participant"]):
            raise RuntimeError(f"Participant leakage in fold {fold}")

        print(
            f"FOLD {fold}: train meals={len(tr)}, test meals={len(te)}, "
            f"train participants={tr['participant'].nunique()}, "
            f"test participants={te['participant'].nunique()}"
        )

        for mode in modes:
            pred,best,inner_rmse=fit_predict(tr,te,mode,args.seed+int(fold))
            hyper_rows.append({
                "outer_fold":int(fold),
                "mode":mode,
                "inner_best_RMSE":inner_rmse,
                "best_params_json":json.dumps(best,sort_keys=True)
            })
            for j,(_,r) in enumerate(te.iterrows()):
                pred_rows.append({
                    "participant":r["participant"],
                    "timestamp":r["timestamp"],
                    "outer_fold":int(fold),
                    "mode":mode,
                    "observed":float(r[OUTCOME]),
                    "predicted":float(pred[j])
                })

    pred=pd.DataFrame(pred_rows)
    wide=pred.pivot_table(
        index=["participant","timestamp","outer_fold","observed"],
        columns="mode",
        values="predicted"
    ).reset_index()

    if len(wide)!=len(z):
        raise RuntimeError(f"Paired OOF rows={len(wide)}, expected {len(z)}")

    y=wide["observed"].to_numpy(float)
    metric_by_mode={mode:metrics(y,wide[mode]) for mode in modes}

    penalty_no_wear=metric_by_mode["image"]["RMSE"]-metric_by_mode["logged"]["RMSE"]
    penalty_with_wear=metric_by_mode["image_wearable"]["RMSE"]-metric_by_mode["logged_wearable"]["RMSE"]
    image_gain=metric_by_mode["image"]["RMSE"]-metric_by_mode["image_wearable"]["RMSE"]
    logged_gain=metric_by_mode["logged"]["RMSE"]-metric_by_mode["logged_wearable"]["RMSE"]
    context_gain=metric_by_mode["context"]["RMSE"]-metric_by_mode["context_wearable"]["RMSE"]
    rescue=(penalty_no_wear-penalty_with_wear)/penalty_no_wear if penalty_no_wear!=0 else np.nan

    boot=participant_bootstrap(wide,args.n_boot,args.seed)

    outdir=root/"CGMacros_Stage2A_Wearable_Incremental"
    outdir.mkdir(parents=True,exist_ok=True)

    d[[
        "participant","timestamp","wear_HR_n_pre60","wear_HR_mean_pre60",
        "wear_HR_sd_pre60","wear_activity_n_pre60","wear_activity_kcal_sum_pre60",
        "wearable_complete_primary"
    ]].to_csv(outdir/"wearable_feature_audit_all1378.csv",index=False)

    z.to_csv(outdir/"wearable_complete_modeling_master.csv",index=False)
    pred.to_csv(outdir/"OOF_predictions_long.csv",index=False)
    wide.to_csv(outdir/"paired_OOF_predictions.csv",index=False)
    pd.DataFrame(hyper_rows).to_csv(outdir/"inner_cv_hyperparameters.csv",index=False)
    boot.to_csv(outdir/"participant_cluster_bootstrap_draws.csv",index=False)

    key={
        "n_meals":int(len(z)),
        "n_participants":int(z["participant"].nunique()),
        "wearable_window":"-60 to -1 min before meal start",
        "wearable_features":WEARABLE,
        "wearable_completeness":"at least 50 of 60 released minute-level values for HR and activity calories",
        "outer_folds":"exact frozen Stage1A participant-level folds",
        "model":"Random forest with the same frozen grid/tuning procedure",
        "metrics_by_mode":metric_by_mode,
        "primary_incremental_results":{
            "wearable_gain_RMSE_context":context_gain,
            "wearable_gain_RMSE_logged":logged_gain,
            "wearable_gain_RMSE_image":image_gain,
            "image_penalty_no_wearable":penalty_no_wear,
            "image_penalty_with_wearable":penalty_with_wear,
            "image_penalty_reduction_by_wearable":penalty_no_wear-penalty_with_wear,
            "rescue_fraction_of_image_penalty":rescue,
            "wearable_gain_RMSE_image_95CI":[
                float(boot["wearable_gain_RMSE_image"].quantile(.025)),
                float(boot["wearable_gain_RMSE_image"].quantile(.975))
            ],
            "image_penalty_with_wearable_95CI":[
                float(boot["delta_RMSE_image_minus_logged_with_wear"].quantile(.025)),
                float(boot["delta_RMSE_image_minus_logged_with_wear"].quantile(.975))
            ],
            "image_penalty_reduction_by_wearable_95CI":[
                float(boot["image_penalty_reduction_by_wearable"].quantile(.025)),
                float(boot["image_penalty_reduction_by_wearable"].quantile(.975))
            ],
            "rescue_fraction_95CI":[
                float(boot["rescue_fraction_of_image_penalty"].quantile(.025)),
                float(boot["rescue_fraction_of_image_penalty"].quantile(.975))
            ]
        }
    }

    (outdir/"stage2A_results.json").write_text(
        json.dumps(key,indent=2,ensure_ascii=False),encoding="utf-8"
    )

    print("\nSTAGE 2A RESULTS")
    print(json.dumps(key,indent=2,ensure_ascii=False))
    print("\nWrote:",outdir)

if __name__=="__main__":
    main()
