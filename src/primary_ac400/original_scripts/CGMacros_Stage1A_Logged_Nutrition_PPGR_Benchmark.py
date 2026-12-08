
from pathlib import Path
import argparse, json, warnings
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupKFold, GridSearchCV
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import pearsonr

warnings.filterwarnings("ignore", category=FutureWarning)

OUTCOME = "PPGR_primary_raw"

CONTEXT_NUM = [
    "Libre_baseline",
    "Age",
    "BMI",
    "A1c PDL (Lab)",
    "meal_hour_sin",
    "meal_hour_cos",
]
CONTEXT_CAT = [
    "meal_type_norm",
    "Gender",
]
LOGGED_NUTRITION = [
    "Calories",
    "Carbs",
    "Protein",
    "Fat",
]

def metric_dict(y, p):
    y=np.asarray(y,float); p=np.asarray(p,float)
    slope, intercept = np.polyfit(p,y,1) if np.std(p)>0 else (np.nan,np.nan)
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y,p))),
        "MAE": float(mean_absolute_error(y,p)),
        "R2": float(r2_score(y,p)),
        "Pearson_r": float(pearsonr(y,p).statistic) if np.std(p)>0 and np.std(y)>0 else np.nan,
        "calibration_slope": float(slope),
        "calibration_intercept": float(intercept),
    }

def make_preprocessor(num_cols, cat_cols, scale_numeric):
    num_pipe = Pipeline([
        ("scale", StandardScaler() if scale_numeric else "passthrough")
    ])
    cat_pipe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols),
    ], remainder="drop")

def make_ridge(num_cols, cat_cols):
    prep=make_preprocessor(num_cols,cat_cols,True)
    pipe=Pipeline([
        ("prep",prep),
        ("model",Ridge())
    ])
    grid={"model__alpha":[0.1,1.0,10.0,100.0]}
    return pipe,grid

def make_rf(num_cols, cat_cols, seed):
    prep=make_preprocessor(num_cols,cat_cols,False)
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

def fit_nested_model(Xtr,ytr,gtr,Xte,model_name,num_cols,cat_cols,seed):
    if model_name=="ridge":
        pipe,grid=make_ridge(num_cols,cat_cols)
    elif model_name=="rf":
        pipe,grid=make_rf(num_cols,cat_cols,seed)
    else:
        raise ValueError(model_name)

    n_groups=len(np.unique(gtr))
    inner_splits=min(4,n_groups)
    if inner_splits < 3:
        raise RuntimeError("Too few training participants for inner CV.")

    search=GridSearchCV(
        pipe,grid,
        scoring="neg_root_mean_squared_error",
        cv=GroupKFold(n_splits=inner_splits),
        n_jobs=-1,
        refit=True,
        return_train_score=False,
    )
    search.fit(Xtr,ytr,groups=gtr)
    pred=search.predict(Xte)
    return pred,search.best_params_,float(-search.best_score_)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",default=r"D:\DigitalDiet\Nutrition5k\raw\CGMacros")
    ap.add_argument("--seed",type=int,default=20260927)
    args=ap.parse_args()

    root=Path(args.root)
    src=root/"CGMacros_Stage0D_Frozen"/"primary_modeling_master.csv"
    if not src.exists():
        raise FileNotFoundError(src)

    d=pd.read_csv(src,low_memory=False)

    # Frozen cohort checks
    if len(d)!=1378 or d["participant"].nunique()!=45:
        raise RuntimeError(f"Frozen cohort mismatch: n={len(d)}, participants={d['participant'].nunique()}")

    required=[OUTCOME,"participant"]+CONTEXT_NUM+CONTEXT_CAT+LOGGED_NUTRITION
    missing=[c for c in required if c not in d.columns]
    if missing:
        raise RuntimeError(f"Missing required columns: {missing}")

    # Primary benchmark uses complete frozen context/nutrition records only.
    # Stage 0D should already be complete; stop rather than silently drop.
    if d[required].isna().any().any():
        bad=d[required].isna().sum()
        raise RuntimeError("Unexpected missing data in frozen primary features:\n"+str(bad[bad>0]))

    y=d[OUTCOME].to_numpy(float)
    groups=d["participant"].astype(str).to_numpy()

    outer=GroupKFold(n_splits=5)
    fold_assignment=np.full(len(d),-1,dtype=int)

    pred_rows=[]
    fold_rows=[]
    hyper_rows=[]

    model_specs=[
        ("mean","context"),
        ("ridge","context"),
        ("ridge","context_plus_logged"),
        ("rf","context"),
        ("rf","context_plus_logged"),
    ]

    for fold,(tr,te) in enumerate(outer.split(d,y,groups),start=1):
        fold_assignment[te]=fold
        train=d.iloc[tr].copy()
        test=d.iloc[te].copy()
        ytr=y[tr]; yte=y[te]
        gtr=groups[tr]

        train_part=set(train["participant"])
        test_part=set(test["participant"])
        if train_part & test_part:
            raise RuntimeError("Participant leakage detected.")

        print(f"\nOUTER FOLD {fold}: train meals={len(tr)}, test meals={len(te)}, "
              f"train participants={len(train_part)}, test participants={len(test_part)}")

        for model_name,feature_set in model_specs:
            if feature_set=="context":
                num_cols=CONTEXT_NUM
                cat_cols=CONTEXT_CAT
            else:
                num_cols=CONTEXT_NUM+LOGGED_NUTRITION
                cat_cols=CONTEXT_CAT

            Xtr=train[num_cols+cat_cols]
            Xte=test[num_cols+cat_cols]

            if model_name=="mean":
                p=np.repeat(float(np.mean(ytr)),len(te))
                best_params={}
                inner_rmse=np.nan
                label="mean"
            else:
                p,best_params,inner_rmse=fit_nested_model(
                    Xtr,ytr,gtr,Xte,model_name,num_cols,cat_cols,args.seed+fold
                )
                label=f"{model_name}_{feature_set}"

            m=metric_dict(yte,p)
            fold_rows.append({
                "outer_fold":fold,
                "model":label,
                "n_test_meals":len(te),
                "n_test_participants":len(test_part),
                **m
            })
            hyper_rows.append({
                "outer_fold":fold,
                "model":label,
                "inner_best_RMSE":inner_rmse,
                "best_params_json":json.dumps(best_params,sort_keys=True)
            })

            for local_idx,global_idx in enumerate(te):
                pred_rows.append({
                    "row_index":int(global_idx),
                    "participant":d.iloc[global_idx]["participant"],
                    "timestamp":d.iloc[global_idx]["timestamp"],
                    "outer_fold":fold,
                    "model":label,
                    "observed_PPGR":float(yte[local_idx]),
                    "predicted_PPGR":float(p[local_idx])
                })

    if np.any(fold_assignment<0):
        raise RuntimeError("Some rows never entered an outer test fold.")

    outdir=root/"CGMacros_Stage1A_Logged_Benchmark"
    outdir.mkdir(parents=True,exist_ok=True)

    d2=d.copy()
    d2["outer_fold"]=fold_assignment
    d2[["participant","timestamp","outer_fold"]].to_csv(
        outdir/"FROZEN_OUTER_FOLD_ASSIGNMENT.csv",index=False
    )

    preds=pd.DataFrame(pred_rows)
    preds.to_csv(outdir/"outer_fold_predictions_long.csv",index=False)
    pd.DataFrame(fold_rows).to_csv(outdir/"fold_level_metrics.csv",index=False)
    pd.DataFrame(hyper_rows).to_csv(outdir/"inner_cv_selected_hyperparameters.csv",index=False)

    # Aggregate out-of-fold predictions: every meal was predicted only when its participant was held out.
    aggregate=[]
    for label,g in preds.groupby("model"):
        m=metric_dict(g["observed_PPGR"],g["predicted_PPGR"])
        aggregate.append({
            "model":label,
            "n_meals":len(g),
            "n_participants":g["participant"].nunique(),
            **m
        })
    agg=pd.DataFrame(aggregate)
    agg.to_csv(outdir/"OOF_aggregate_metrics.csv",index=False)

    # Increment from logged nutrition within each model family.
    wide=preds.pivot_table(
        index=["row_index","participant","timestamp","outer_fold","observed_PPGR"],
        columns="model",values="predicted_PPGR"
    ).reset_index()

    contrasts={}
    for fam in ["ridge","rf"]:
        c=f"{fam}_context"
        n=f"{fam}_context_plus_logged"
        if c in wide.columns and n in wide.columns:
            mc=metric_dict(wide["observed_PPGR"],wide[c])
            mn=metric_dict(wide["observed_PPGR"],wide[n])
            contrasts[fam]={
                "context_RMSE":mc["RMSE"],
                "context_plus_logged_RMSE":mn["RMSE"],
                "delta_RMSE_logged_minus_context":mn["RMSE"]-mc["RMSE"],
                "context_MAE":mc["MAE"],
                "context_plus_logged_MAE":mn["MAE"],
                "delta_MAE_logged_minus_context":mn["MAE"]-mc["MAE"]
            }

    summary={
        "n_meals":int(len(d)),
        "n_participants":int(d["participant"].nunique()),
        "outer_cv":"5-fold GroupKFold by participant",
        "inner_cv":"4-fold GroupKFold by participant within each outer training set",
        "primary_outcome":"raw Libre positive iAUC0-120",
        "models":[
            "training mean baseline",
            "Ridge context-only",
            "Ridge context+logged nutrition",
            "Random forest context-only",
            "Random forest context+logged nutrition"
        ],
        "common_context":CONTEXT_NUM+CONTEXT_CAT,
        "logged_nutrition":LOGGED_NUTRITION,
        "contrasts":contrasts
    }
    (outdir/"stage1A_summary.json").write_text(
        json.dumps(summary,indent=2,ensure_ascii=False),encoding="utf-8"
    )

    print("\nOOF aggregate metrics:")
    print(agg.to_string(index=False))
    print("\nLogged-nutrition incremental contrasts:")
    print(json.dumps(contrasts,indent=2))
    print("\nWrote:",outdir)

if __name__=="__main__":
    main()
