
from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import Ridge
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold, GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import pearsonr, spearmanr

OUTCOME="PPGR_primary_raw"

RAW_IMAGE=[
    "image_pred_Calories",
    "image_pred_Carbs",
    "image_pred_Protein",
    "image_pred_Fat",
]
LOGGED=["Calories","Carbs","Protein","Fat"]
CALIB=["calib_Calories","calib_Carbs","calib_Protein","calib_Fat"]

CONTEXT_NUM=[
    "Libre_baseline",
    "Age",
    "BMI",
    "A1c PDL (Lab)",
    "meal_hour_sin",
    "meal_hour_cos",
]
CONTEXT_CAT=["meal_type_norm","Gender"]
ALPHAS=[0.01,0.1,1.0,10.0,100.0,1000.0]

def reg_metrics(y,p):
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

def agreement(y,p):
    y=np.asarray(y,float); p=np.asarray(p,float)
    return {
        "RMSE_discrepancy":float(np.sqrt(mean_squared_error(y,p))),
        "MAE_discrepancy":float(mean_absolute_error(y,p)),
        "mean_bias_image_minus_logged":float(np.mean(p-y)),
        "Pearson_r":float(pearsonr(y,p).statistic) if np.std(y)>0 and np.std(p)>0 else np.nan,
        "Spearman_rho":float(spearmanr(y,p).statistic) if np.std(y)>0 and np.std(p)>0 else np.nan,
    }

def ridge_pipe(alpha=None):
    if alpha is None:
        return Pipeline([("scale",StandardScaler()),("ridge",Ridge())])
    return Pipeline([("scale",StandardScaler()),("ridge",Ridge(alpha=alpha))])

def select_alpha(X,y,groups,n_splits=4):
    n_groups=len(np.unique(groups))
    ns=min(n_splits,n_groups)
    if ns<2:
        raise RuntimeError("Not enough groups for grouped alpha selection.")
    gs=GridSearchCV(
        ridge_pipe(),
        {"ridge__alpha":ALPHAS},
        scoring="neg_root_mean_squared_error",
        cv=GroupKFold(n_splits=ns),
        n_jobs=-1,
        refit=True
    )
    gs.fit(X,y,groups=groups)
    return float(gs.best_params_["ridge__alpha"]),float(-gs.best_score_)

def strict_nested_crossfit(X,y,groups,outer_fold,target_name,hyper_rows):
    """
    Produce outer-training adapter features with fully nested participant-group CV:
      cross-fit validation participant never contributes to its own alpha selection.
    """
    pred=np.full(len(y),np.nan,float)
    cf=GroupKFold(n_splits=4)

    for cf_fold,(subtr,val) in enumerate(cf.split(X,y,groups),1):
        if set(groups[subtr]) & set(groups[val]):
            raise RuntimeError("Leakage in nested calibration cross-fit.")

        alpha,score=select_alpha(
            X[subtr],y[subtr],groups[subtr],n_splits=3
        )
        m=ridge_pipe(alpha)
        m.fit(X[subtr],y[subtr])
        pred[val]=m.predict(X[val])

        hyper_rows.append({
            "outer_fold":int(outer_fold),
            "target_nutrient":target_name,
            "stage":"outer_train_nested_crossfit",
            "crossfit_fold":int(cf_fold),
            "selected_alpha":alpha,
            "inner_best_RMSE":score,
            "n_fit_images":int(len(subtr)),
            "n_validation_images":int(len(val)),
            "n_fit_participants":int(len(np.unique(groups[subtr]))),
            "n_validation_participants":int(len(np.unique(groups[val]))),
        })

    if np.isnan(pred).any():
        raise RuntimeError("Nested cross-fit produced missing training features.")
    return pred

def fit_outer_test_adapter(Xtr,ytr,gtr,Xte,outer_fold,target_name,hyper_rows):
    """
    Held-out outer-test prediction: alpha is selected using only outer-training participants.
    """
    alpha,score=select_alpha(Xtr,ytr,gtr,n_splits=4)
    m=ridge_pipe(alpha)
    m.fit(Xtr,ytr)
    hyper_rows.append({
        "outer_fold":int(outer_fold),
        "target_nutrient":target_name,
        "stage":"outer_test_full_outer_train",
        "crossfit_fold":None,
        "selected_alpha":alpha,
        "inner_best_RMSE":score,
        "n_fit_images":int(len(ytr)),
        "n_validation_images":None,
        "n_fit_participants":int(len(np.unique(gtr))),
        "n_validation_participants":None,
    })
    return m.predict(Xte)

def build_rf(num_cols,seed):
    prep=ColumnTransformer([
        ("num","passthrough",num_cols),
        ("cat",OneHotEncoder(handle_unknown="ignore",sparse_output=False),CONTEXT_CAT)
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
    num_cols=CONTEXT_NUM+CALIB
    Xtr=train[num_cols+CONTEXT_CAT]
    Xte=test[num_cols+CONTEXT_CAT]
    ytr=train[OUTCOME].to_numpy(float)
    groups=train["participant"].astype(str).to_numpy()

    pipe,grid=build_rf(num_cols,seed)
    gs=GridSearchCV(
        pipe,grid,
        scoring="neg_root_mean_squared_error",
        cv=GroupKFold(n_splits=4),
        n_jobs=-1,
        refit=True
    )
    gs.fit(Xtr,ytr,groups=groups)
    return gs.predict(Xte),gs.best_params_,float(-gs.best_score_)

def bootstrap(wide,n_boot,seed):
    pids=np.array(sorted(wide["participant"].unique()))
    by_pid={pid:wide.index[wide["participant"]==pid].to_numpy() for pid in pids}
    rng=np.random.default_rng(seed)
    rows=[]
    for b in range(n_boot):
        sampled=rng.choice(pids,size=len(pids),replace=True)
        idx=np.concatenate([by_pid[p] for p in sampled])
        z=wide.loc[idx]
        y=z["observed_PPGR"].to_numpy(float)
        ml=reg_metrics(y,z["rf_context_plus_logged"])
        mr=reg_metrics(y,z["rf_context_plus_image"])
        mc=reg_metrics(y,z["rf_context_plus_calibrated_image_strict_nested"])

        raw_penalty=mr["RMSE"]-ml["RMSE"]
        cal_penalty=mc["RMSE"]-ml["RMSE"]
        rescue=mr["RMSE"]-mc["RMSE"]

        rows.append({
            "replicate":b,
            "raw_image_penalty_vs_logged":raw_penalty,
            "strict_nested_calibrated_image_penalty_vs_logged":cal_penalty,
            "RMSE_improvement_strict_nested_calibrated_vs_raw_image":rescue,
            "fraction_raw_image_penalty_recovered":
                rescue/raw_penalty if raw_penalty!=0 else np.nan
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
    folds_path=root/"CGMacros_Stage1A_Logged_Benchmark"/"FROZEN_OUTER_FOLD_ASSIGNMENT.csv"
    stage1c_path=root/"CGMacros_Stage1C_Logged_vs_Image_PPGR"/"paired_OOF_predictions_1378.csv"

    for p in [data_path,folds_path,stage1c_path]:
        if not p.exists():
            raise FileNotFoundError(p)

    d=pd.read_csv(data_path,low_memory=False)
    folds=pd.read_csv(folds_path,low_memory=False)
    old=pd.read_csv(stage1c_path,low_memory=False)

    for x in [d,folds,old]:
        x["timestamp"]=pd.to_datetime(x["timestamp"],errors="coerce").astype(str)

    d=d.merge(
        folds[["participant","timestamp","outer_fold"]],
        on=["participant","timestamp"],how="left",validate="one_to_one"
    )

    if len(d)!=1378 or d["participant"].nunique()!=45:
        raise RuntimeError("Unexpected frozen cohort.")
    if d["outer_fold"].isna().any():
        raise RuntimeError("Missing frozen outer-fold assignment.")

    calibrated_test_rows=[]
    ppgr_rows=[]
    cal_hyper=[]
    rf_hyper=[]

    for fold in sorted(d["outer_fold"].astype(int).unique()):
        tr=d[d["outer_fold"].astype(int)!=fold].copy().reset_index(drop=True)
        te=d[d["outer_fold"].astype(int)==fold].copy().reset_index(drop=True)

        if set(tr["participant"]) & set(te["participant"]):
            raise RuntimeError(f"Participant leakage in fold {fold}")

        print(
            f"OUTER FOLD {fold}: train={len(tr)}, test={len(te)}, "
            f"train participants={tr['participant'].nunique()}, "
            f"test participants={te['participant'].nunique()}"
        )

        Xtr=tr[RAW_IMAGE].to_numpy(float)
        Xte=te[RAW_IMAGE].to_numpy(float)
        groups=tr["participant"].astype(str).to_numpy()
        tr_cal=np.zeros((len(tr),4),dtype=float)
        te_cal=np.zeros((len(te),4),dtype=float)

        for j,target in enumerate(LOGGED):
            ytr=tr[target].to_numpy(float)

            tr_cal[:,j]=strict_nested_crossfit(
                Xtr,ytr,groups,fold,target,cal_hyper
            )
            te_cal[:,j]=fit_outer_test_adapter(
                Xtr,ytr,groups,Xte,fold,target,cal_hyper
            )

        tr_cal=np.maximum(tr_cal,0.0)
        te_cal=np.maximum(te_cal,0.0)

        for j,c in enumerate(CALIB):
            tr[c]=tr_cal[:,j]
            te[c]=te_cal[:,j]

        for _,r in te.iterrows():
            calibrated_test_rows.append({
                "participant":r["participant"],
                "timestamp":r["timestamp"],
                "outer_fold":int(fold),
                **{LOGGED[j]:float(r[LOGGED[j]]) for j in range(4)},
                **{RAW_IMAGE[j]:float(r[RAW_IMAGE[j]]) for j in range(4)},
                **{CALIB[j]:float(r[CALIB[j]]) for j in range(4)},
            })

        pred,best,inner_ppgr=fit_downstream_rf(tr,te,args.seed+int(fold))
        rf_hyper.append({
            "outer_fold":int(fold),
            "inner_best_RMSE":inner_ppgr,
            "best_params_json":json.dumps(best,sort_keys=True)
        })
        for i,(_,r) in enumerate(te.iterrows()):
            ppgr_rows.append({
                "participant":r["participant"],
                "timestamp":r["timestamp"],
                "outer_fold":int(fold),
                "observed_PPGR":float(r[OUTCOME]),
                "rf_context_plus_calibrated_image_strict_nested":float(pred[i])
            })

    caltest=pd.DataFrame(calibrated_test_rows)
    ppgr=pd.DataFrame(ppgr_rows)
    if len(caltest)!=1378 or len(ppgr)!=1378:
        raise RuntimeError("Outer-test output count mismatch.")

    nutrient_results={}
    for j,target in enumerate(LOGGED):
        y=caltest[target].to_numpy(float)
        nutrient_results[target]={
            "raw_zero_shot":agreement(y,caltest[RAW_IMAGE[j]]),
            "strict_nested_target_domain_recalibrated":agreement(y,caltest[CALIB[j]])
        }

    keep=[
        "participant","timestamp","outer_fold","observed_PPGR",
        "rf_context","rf_context_plus_logged","rf_context_plus_image"
    ]
    old=old[keep].copy()
    wide=old.merge(
        ppgr,
        on=["participant","timestamp","outer_fold","observed_PPGR"],
        how="inner",validate="one_to_one"
    )
    if len(wide)!=1378:
        raise RuntimeError(f"Paired downstream rows={len(wide)}, expected 1378.")

    y=wide["observed_PPGR"].to_numpy(float)
    m_logged=reg_metrics(y,wide["rf_context_plus_logged"])
    m_raw=reg_metrics(y,wide["rf_context_plus_image"])
    m_cal=reg_metrics(y,wide["rf_context_plus_calibrated_image_strict_nested"])

    raw_penalty=m_raw["RMSE"]-m_logged["RMSE"]
    cal_penalty=m_cal["RMSE"]-m_logged["RMSE"]
    rescue=m_raw["RMSE"]-m_cal["RMSE"]
    boot=bootstrap(wide,args.n_boot,args.seed)

    outdir=root/"CGMacros_Stage3A2_StrictNested_Recalibration"
    outdir.mkdir(parents=True,exist_ok=True)

    caltest.to_csv(outdir/"outer_test_calibrated_nutrition_predictions.csv",index=False)
    wide.to_csv(outdir/"paired_PPGR_OOF_predictions.csv",index=False)
    pd.DataFrame(cal_hyper).to_csv(outdir/"nutrition_calibration_hyperparameters_nested.csv",index=False)
    pd.DataFrame(rf_hyper).to_csv(outdir/"downstream_RF_hyperparameters.csv",index=False)
    boot.to_csv(outdir/"participant_cluster_bootstrap_draws.csv",index=False)

    key={
        "n_meals":1378,
        "n_participants":45,
        "audit_purpose":"Strict rerun removing meta-level leakage in Stage3A outer-training calibrated features.",
        "adapter_inputs":"four frozen zero-shot image-derived nutrient outputs only",
        "adapter_labels":"CGMacros logged nutrition from training participants only",
        "outer_test_rule":"No held-out participant contributes to nutrient recalibration, hyperparameter selection, or PPGR model fitting.",
        "outer_train_feature_rule":"Each outer-training meal receives a calibrated feature from a Ridge adapter whose alpha and coefficients were selected/fitted without that participant.",
        "nonnegative_constraint":"Recalibrated nutrient values clipped at 0 after prediction.",
        "nutrient_agreement_outer_test":nutrient_results,
        "PPGR":{
            "logged":m_logged,
            "raw_zero_shot_image":m_raw,
            "strict_nested_recalibrated_image":m_cal,
            "raw_image_penalty_vs_logged_RMSE":raw_penalty,
            "strict_nested_recalibrated_image_penalty_vs_logged_RMSE":cal_penalty,
            "strict_nested_recalibrated_image_penalty_vs_logged_95CI":[
                float(boot["strict_nested_calibrated_image_penalty_vs_logged"].quantile(.025)),
                float(boot["strict_nested_calibrated_image_penalty_vs_logged"].quantile(.975))
            ],
            "RMSE_improvement_strict_nested_recalibrated_vs_raw_image":rescue,
            "RMSE_improvement_strict_nested_recalibrated_vs_raw_image_95CI":[
                float(boot["RMSE_improvement_strict_nested_calibrated_vs_raw_image"].quantile(.025)),
                float(boot["RMSE_improvement_strict_nested_calibrated_vs_raw_image"].quantile(.975))
            ],
            "fraction_raw_image_penalty_recovered":
                rescue/raw_penalty if raw_penalty!=0 else np.nan,
            "fraction_recovered_95CI":[
                float(boot["fraction_raw_image_penalty_recovered"].quantile(.025)),
                float(boot["fraction_raw_image_penalty_recovered"].quantile(.975))
            ]
        }
    }
    (outdir/"stage3A2_strict_nested_results.json").write_text(
        json.dumps(key,indent=2,ensure_ascii=False),encoding="utf-8"
    )

    compact={
        "logged_RMSE":m_logged["RMSE"],
        "raw_image_RMSE":m_raw["RMSE"],
        "strict_nested_recalibrated_image_RMSE":m_cal["RMSE"],
        "raw_image_penalty_vs_logged":raw_penalty,
        "strict_nested_recalibrated_penalty_vs_logged":cal_penalty,
        "improvement_vs_raw_image":rescue,
        "improvement_95CI":[
            float(boot["RMSE_improvement_strict_nested_calibrated_vs_raw_image"].quantile(.025)),
            float(boot["RMSE_improvement_strict_nested_calibrated_vs_raw_image"].quantile(.975))
        ],
        "fraction_penalty_recovered":
            rescue/raw_penalty if raw_penalty!=0 else np.nan
    }
    print(json.dumps(compact,indent=2,ensure_ascii=False))
    print("\nWrote:",outdir)

if __name__=="__main__":
    main()
