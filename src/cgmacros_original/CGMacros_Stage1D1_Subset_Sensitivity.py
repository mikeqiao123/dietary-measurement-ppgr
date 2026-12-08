
from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import pearsonr

PRED_COLS = ["rf_context","rf_context_plus_logged","rf_context_plus_image"]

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

def summarize_subset(d):
    y=d["observed_PPGR"].to_numpy(float)
    out={m:metrics(y,d[m].to_numpy(float)) for m in PRED_COLS}

    context=out["rf_context"]
    logged=out["rf_context_plus_logged"]
    image=out["rf_context_plus_image"]

    logged_gain=context["RMSE"]-logged["RMSE"]
    image_gain=context["RMSE"]-image["RMSE"]

    return {
        "n_meals":int(len(d)),
        "n_participants":int(d["participant"].nunique()),
        "context_only":context,
        "context_plus_logged":logged,
        "context_plus_image":image,
        "delta_RMSE_image_minus_logged":image["RMSE"]-logged["RMSE"],
        "delta_MAE_image_minus_logged":image["MAE"]-logged["MAE"],
        "delta_RMSE_image_minus_context":image["RMSE"]-context["RMSE"],
        "logged_gain_RMSE_context_minus_logged":logged_gain,
        "image_gain_RMSE_context_minus_image":image_gain,
        "fraction_of_logged_RMSE_gain_retained_by_image":
            (image_gain/logged_gain) if logged_gain != 0 else np.nan
    }

def bootstrap_subset(d,n_boot,seed):
    pids=np.array(sorted(d["participant"].unique()))
    by_pid={pid:d.index[d["participant"]==pid].to_numpy() for pid in pids}
    rng=np.random.default_rng(seed)
    rows=[]

    for b in range(n_boot):
        sampled=rng.choice(pids,size=len(pids),replace=True)
        idx=np.concatenate([by_pid[p] for p in sampled])
        z=d.loc[idx]
        y=z["observed_PPGR"].to_numpy(float)

        mc=metrics(y,z["rf_context"].to_numpy(float))
        ml=metrics(y,z["rf_context_plus_logged"].to_numpy(float))
        mi=metrics(y,z["rf_context_plus_image"].to_numpy(float))

        lg=mc["RMSE"]-ml["RMSE"]
        ig=mc["RMSE"]-mi["RMSE"]

        rows.append({
            "replicate":b,
            "delta_RMSE_image_minus_logged":mi["RMSE"]-ml["RMSE"],
            "delta_MAE_image_minus_logged":mi["MAE"]-ml["MAE"],
            "delta_RMSE_image_minus_context":mi["RMSE"]-mc["RMSE"],
            "logged_gain_RMSE_context_minus_logged":lg,
            "image_gain_RMSE_context_minus_image":ig,
            "fraction_retained":ig/lg if lg != 0 else np.nan
        })
    return pd.DataFrame(rows)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",default=r"D:\DigitalDiet\Nutrition5k\raw\CGMacros")
    ap.add_argument("--n-boot",type=int,default=5000)
    ap.add_argument("--seed",type=int,default=20260927)
    args=ap.parse_args()

    root=Path(args.root)
    paired_path=root/"CGMacros_Stage1C_Logged_vs_Image_PPGR"/"paired_OOF_predictions_1378.csv"
    meta_path=root/"CGMacros_Stage1B_ImageNutrition"/"image_nutrition_predictions_1378.csv"

    for p in [paired_path,meta_path]:
        if not p.exists():
            raise FileNotFoundError(p)

    pred=pd.read_csv(paired_path,low_memory=False)
    meta=pd.read_csv(meta_path,low_memory=False)

    pred["timestamp"]=pd.to_datetime(pred["timestamp"],errors="coerce").astype(str)
    meta["timestamp"]=pd.to_datetime(meta["timestamp"],errors="coerce").astype(str)

    # Keep only sensitivity metadata needed here.
    keep=["participant","timestamp"]
    for c in ["nutrition_qc_clean","sensitivity_no_prev120","no_prev_meal_120",
              "sensitivity_main_meals_only","main_meal_only"]:
        if c in meta.columns:
            keep.append(c)
    meta2=meta[keep].drop_duplicates(["participant","timestamp"])

    d=pred.merge(meta2,on=["participant","timestamp"],how="left",validate="one_to_one")
    if len(d)!=1378:
        raise RuntimeError(f"Expected 1378 paired OOF rows, found {len(d)}")

    # Resolve frozen flags with fallbacks.
    if "nutrition_qc_clean" not in d.columns:
        raise RuntimeError("nutrition_qc_clean flag missing.")

    if "sensitivity_no_prev120" in d.columns:
        prev_flag=as_bool(d["sensitivity_no_prev120"])
    elif "no_prev_meal_120" in d.columns:
        prev_flag=as_bool(d["no_prev_meal_120"])
    else:
        raise RuntimeError("Previous-meal-gap sensitivity flag missing.")

    if "sensitivity_main_meals_only" in d.columns:
        main_flag=as_bool(d["sensitivity_main_meals_only"])
    elif "main_meal_only" in d.columns:
        main_flag=as_bool(d["main_meal_only"])
    else:
        raise RuntimeError("Main-meals-only sensitivity flag missing.")

    masks={
        "primary_all":pd.Series(True,index=d.index),
        "nutrition_qc_clean":as_bool(d["nutrition_qc_clean"]),
        "previous_meal_gap_ge_120min":prev_flag,
        "main_meals_only":main_flag,
    }

    outdir=root/"CGMacros_Stage1D1_Subset_Sensitivity"
    outdir.mkdir(parents=True,exist_ok=True)

    results={}
    compact_rows=[]

    for i,(name,mask) in enumerate(masks.items()):
        z=d.loc[mask].copy().reset_index(drop=True)
        if len(z)==0:
            raise RuntimeError(f"{name}: zero rows.")

        point=summarize_subset(z)
        boot=bootstrap_subset(z,args.n_boot,args.seed+i)

        point["delta_RMSE_image_minus_logged_95CI"]=[
            float(boot["delta_RMSE_image_minus_logged"].quantile(.025)),
            float(boot["delta_RMSE_image_minus_logged"].quantile(.975))
        ]
        point["delta_MAE_image_minus_logged_95CI"]=[
            float(boot["delta_MAE_image_minus_logged"].quantile(.025)),
            float(boot["delta_MAE_image_minus_logged"].quantile(.975))
        ]
        point["delta_RMSE_image_minus_context_95CI"]=[
            float(boot["delta_RMSE_image_minus_context"].quantile(.025)),
            float(boot["delta_RMSE_image_minus_context"].quantile(.975))
        ]

        results[name]=point
        boot.to_csv(outdir/f"bootstrap_{name}.csv",index=False)

        compact_rows.append({
            "analysis":name,
            "n_meals":point["n_meals"],
            "n_participants":point["n_participants"],
            "RMSE_context":point["context_only"]["RMSE"],
            "RMSE_logged":point["context_plus_logged"]["RMSE"],
            "RMSE_image":point["context_plus_image"]["RMSE"],
            "delta_RMSE_image_minus_logged":point["delta_RMSE_image_minus_logged"],
            "delta_RMSE_ci_low":point["delta_RMSE_image_minus_logged_95CI"][0],
            "delta_RMSE_ci_high":point["delta_RMSE_image_minus_logged_95CI"][1],
            "fraction_logged_gain_retained":point["fraction_of_logged_RMSE_gain_retained_by_image"]
        })

    pd.DataFrame(compact_rows).to_csv(outdir/"stage1D1_compact_summary.csv",index=False)
    (outdir/"stage1D1_results.json").write_text(
        json.dumps(results,indent=2,ensure_ascii=False),encoding="utf-8"
    )

    print(json.dumps({
        k:{
            "n_meals":v["n_meals"],
            "n_participants":v["n_participants"],
            "delta_RMSE_image_minus_logged":v["delta_RMSE_image_minus_logged"],
            "delta_RMSE_95CI":v["delta_RMSE_image_minus_logged_95CI"],
            "fraction_logged_gain_retained":v["fraction_of_logged_RMSE_gain_retained_by_image"]
        }
        for k,v in results.items()
    },indent=2,ensure_ascii=False))
    print("\nWrote:",outdir)

if __name__=="__main__":
    main()
