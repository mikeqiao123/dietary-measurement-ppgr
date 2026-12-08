
from pathlib import Path
import argparse, json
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
IMAGE_NUTRITION=[
    "image_pred_Calories",
    "image_pred_Carbs",
    "image_pred_Protein",
    "image_pred_Fat",
]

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

def make_preprocessor(num_cols,cat_cols,scale):
    return ColumnTransformer([
        ("num",StandardScaler() if scale else "passthrough",num_cols),
        ("cat",OneHotEncoder(handle_unknown="ignore",sparse_output=False),cat_cols),
    ],remainder="drop")

def make_model(name,num_cols,cat_cols,seed):
    if name=="rf":
        pipe=Pipeline([
            ("prep",make_preprocessor(num_cols,cat_cols,False)),
            ("model",RandomForestRegressor(
                n_estimators=400,random_state=seed,n_jobs=-1
            ))
        ])
        grid={
            "model__min_samples_leaf":[2,5,10],
            "model__max_features":[0.5,1.0],
        }
    elif name=="ridge":
        pipe=Pipeline([
            ("prep",make_preprocessor(num_cols,cat_cols,True)),
            ("model",Ridge())
        ])
        grid={"model__alpha":[0.1,1.0,10.0,100.0]}
    else:
        raise ValueError(name)
    return pipe,grid

def nested_fit_predict(train,test,model_name,seed):
    num_cols=CONTEXT_NUM+IMAGE_NUTRITION
    cat_cols=CONTEXT_CAT
    Xtr=train[num_cols+cat_cols]
    Xte=test[num_cols+cat_cols]
    ytr=train[OUTCOME].to_numpy(float)
    groups=train["participant"].astype(str).to_numpy()

    pipe,grid=make_model(model_name,num_cols,cat_cols,seed)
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
    idx={pid:wide.index[wide["participant"]==pid].to_numpy() for pid in pids}
    rng=np.random.default_rng(seed)
    rows=[]
    for b in range(n_boot):
        sampled=rng.choice(pids,size=len(pids),replace=True)
        ii=np.concatenate([idx[p] for p in sampled])
        z=wide.loc[ii]
        y=z["observed_PPGR"].to_numpy(float)

        mr=metrics(y,z["rf_context"].to_numpy(float))
        ml=metrics(y,z["rf_context_plus_logged"].to_numpy(float))
        mi=metrics(y,z["rf_context_plus_image"].to_numpy(float))

        rows.append({
            "replicate":b,
            "rmse_context":mr["RMSE"],
            "rmse_logged":ml["RMSE"],
            "rmse_image":mi["RMSE"],
            "delta_RMSE_image_minus_logged":mi["RMSE"]-ml["RMSE"],
            "delta_RMSE_image_minus_context":mi["RMSE"]-mr["RMSE"],
            "logged_gain_context_minus_logged":mr["RMSE"]-ml["RMSE"],
            "image_gain_context_minus_image":mr["RMSE"]-mi["RMSE"],
            "delta_MAE_image_minus_logged":mi["MAE"]-ml["MAE"],
        })
    return pd.DataFrame(rows)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",default=r"D:\DigitalDiet\Nutrition5k\raw\CGMacros")
    ap.add_argument("--seed",type=int,default=20260927)
    ap.add_argument("--n-boot",type=int,default=5000)
    args=ap.parse_args()

    root=Path(args.root)
    image_path=root/"CGMacros_Stage1B_ImageNutrition"/"image_nutrition_predictions_1378.csv"
    fold_path=root/"CGMacros_Stage1A_Logged_Benchmark"/"FROZEN_OUTER_FOLD_ASSIGNMENT.csv"
    logged_pred_path=root/"CGMacros_Stage1A_Logged_Benchmark"/"outer_fold_predictions_long.csv"

    for p in [image_path,fold_path,logged_pred_path]:
        if not p.exists():
            raise FileNotFoundError(p)

    d=pd.read_csv(image_path,low_memory=False)
    folds=pd.read_csv(fold_path,low_memory=False)
    logged_long=pd.read_csv(logged_pred_path,low_memory=False)

    # Stable key normalization
    d["timestamp"]=pd.to_datetime(d["timestamp"],errors="coerce").astype(str)
    folds["timestamp"]=pd.to_datetime(folds["timestamp"],errors="coerce").astype(str)
    logged_long["timestamp"]=pd.to_datetime(logged_long["timestamp"],errors="coerce").astype(str)

    d=d.merge(
        folds[["participant","timestamp","outer_fold"]],
        on=["participant","timestamp"],how="left",validate="one_to_one"
    )
    if d["outer_fold"].isna().any():
        raise RuntimeError("Some CGMacros meals did not match the frozen outer-fold assignment.")
    if len(d)!=1378 or d["participant"].nunique()!=45:
        raise RuntimeError(f"Unexpected cohort: {len(d)} meals, {d['participant'].nunique()} participants")

    required=[OUTCOME,"participant","outer_fold"]+CONTEXT_NUM+CONTEXT_CAT+IMAGE_NUTRITION
    if d[required].isna().any().any():
        bad=d[required].isna().sum()
        raise RuntimeError("Missing values in primary Stage1C inputs:\n"+str(bad[bad>0]))

    pred_rows=[]
    hyper_rows=[]

    for fold in sorted(d["outer_fold"].astype(int).unique()):
        tr=d[d["outer_fold"].astype(int)!=fold].copy()
        te=d[d["outer_fold"].astype(int)==fold].copy()

        if set(tr["participant"]) & set(te["participant"]):
            raise RuntimeError(f"Participant leakage in fold {fold}")

        print(
            f"FOLD {fold}: train meals={len(tr)}, test meals={len(te)}, "
            f"train participants={tr['participant'].nunique()}, "
            f"test participants={te['participant'].nunique()}"
        )

        for model_name in ["rf","ridge"]:
            pred,best,inner_rmse=nested_fit_predict(
                tr,te,model_name,args.seed+int(fold)
            )
            label=f"{model_name}_context_plus_image"
            hyper_rows.append({
                "outer_fold":int(fold),
                "model":label,
                "inner_best_RMSE":inner_rmse,
                "best_params_json":json.dumps(best,sort_keys=True)
            })
            for j,(_,r) in enumerate(te.iterrows()):
                pred_rows.append({
                    "participant":r["participant"],
                    "timestamp":r["timestamp"],
                    "outer_fold":int(fold),
                    "model":label,
                    "observed_PPGR":float(r[OUTCOME]),
                    "predicted_PPGR":float(pred[j])
                })

    image_preds=pd.DataFrame(pred_rows)

    outdir=root/"CGMacros_Stage1C_Logged_vs_Image_PPGR"
    outdir.mkdir(parents=True,exist_ok=True)
    image_preds.to_csv(outdir/"image_PPGR_OOF_predictions_long.csv",index=False)
    pd.DataFrame(hyper_rows).to_csv(outdir/"image_inner_cv_hyperparameters.csv",index=False)

    # Retrieve the already-frozen Stage1A RF logged/context predictions.
    wanted=logged_long[
        logged_long["model"].isin(["rf_context","rf_context_plus_logged"])
    ].copy()

    # Build one paired row per held-out meal.
    logged_wide=wanted.pivot_table(
        index=["participant","timestamp","outer_fold","observed_PPGR"],
        columns="model",values="predicted_PPGR"
    ).reset_index()

    image_rf=image_preds[image_preds["model"]=="rf_context_plus_image"][
        ["participant","timestamp","outer_fold","observed_PPGR","predicted_PPGR"]
    ].rename(columns={"predicted_PPGR":"rf_context_plus_image"})

    wide=logged_wide.merge(
        image_rf,
        on=["participant","timestamp","outer_fold","observed_PPGR"],
        how="inner",validate="one_to_one"
    )

    if len(wide)!=1378:
        raise RuntimeError(f"Paired comparison has {len(wide)} meals, expected 1378.")

    y=wide["observed_PPGR"].to_numpy(float)
    m_context=metrics(y,wide["rf_context"])
    m_logged=metrics(y,wide["rf_context_plus_logged"])
    m_image=metrics(y,wide["rf_context_plus_image"])

    logged_gain=m_context["RMSE"]-m_logged["RMSE"]
    image_gain=m_context["RMSE"]-m_image["RMSE"]
    retained_fraction=image_gain/logged_gain if logged_gain!=0 else np.nan

    boot=participant_bootstrap(wide,args.n_boot,args.seed)
    boot.to_csv(outdir/"participant_cluster_bootstrap_draws.csv",index=False)
    wide.to_csv(outdir/"paired_OOF_predictions_1378.csv",index=False)

    key={
        "n_meals":int(len(wide)),
        "n_participants":int(wide["participant"].nunique()),
        "primary_model":"Random forest",
        "outer_folds":"exact Stage1A frozen participant-level folds",
        "inner_tuning":"same grid/procedure as Stage1A, performed separately inside each outer-training set",
        "image_nutrition":"raw zero-shot frozen Nutrition5k ResNet50 predictions; no clipping and no CGMacros fine-tuning",
        "context_only":m_context,
        "context_plus_logged":m_logged,
        "context_plus_image":m_image,
        "primary_contrast":{
            "delta_RMSE_image_minus_logged":m_image["RMSE"]-m_logged["RMSE"],
            "delta_RMSE_95CI":[
                float(boot["delta_RMSE_image_minus_logged"].quantile(.025)),
                float(boot["delta_RMSE_image_minus_logged"].quantile(.975))
            ],
            "delta_MAE_image_minus_logged":m_image["MAE"]-m_logged["MAE"],
            "delta_MAE_95CI":[
                float(boot["delta_MAE_image_minus_logged"].quantile(.025)),
                float(boot["delta_MAE_image_minus_logged"].quantile(.975))
            ]
        },
        "context_reference":{
            "logged_gain_RMSE_context_minus_logged":logged_gain,
            "image_gain_RMSE_context_minus_image":image_gain,
            "fraction_of_logged_RMSE_gain_retained_by_image":retained_fraction,
            "delta_RMSE_image_minus_context":m_image["RMSE"]-m_context["RMSE"],
            "delta_RMSE_image_minus_context_95CI":[
                float(boot["delta_RMSE_image_minus_context"].quantile(.025)),
                float(boot["delta_RMSE_image_minus_context"].quantile(.975))
            ]
        }
    }

    (outdir/"stage1C_primary_results.json").write_text(
        json.dumps(key,indent=2,ensure_ascii=False),encoding="utf-8"
    )

    print("\nPRIMARY RESULTS")
    print(json.dumps(key,indent=2,ensure_ascii=False))
    print("\nWrote:",outdir)

if __name__=="__main__":
    main()
