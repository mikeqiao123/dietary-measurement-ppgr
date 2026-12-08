
from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import pearsonr

def metrics(y,p):
    y=np.asarray(y,float); p=np.asarray(p,float)
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y,p))),
        "MAE": float(mean_absolute_error(y,p)),
        "R2": float(r2_score(y,p)),
        "Pearson_r": float(pearsonr(y,p).statistic)
            if np.std(y)>0 and np.std(p)>0 else np.nan
    }

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",default=r"D:\DigitalDiet\Nutrition5k\raw\CGMacros")
    ap.add_argument("--n-boot",type=int,default=5000)
    ap.add_argument("--seed",type=int,default=20260927)
    args=ap.parse_args()

    root=Path(args.root)
    src=root/"CGMacros_Stage1A_Logged_Benchmark"/"outer_fold_predictions_long.csv"
    if not src.exists():
        raise FileNotFoundError(src)

    p=pd.read_csv(src,low_memory=False)

    required_models=[
        "rf_context","rf_context_plus_logged",
        "ridge_context","ridge_context_plus_logged"
    ]
    missing=[m for m in required_models if m not in set(p["model"])]
    if missing:
        raise RuntimeError(f"Missing models: {missing}")

    # Wide paired table: one row per held-out meal, all models aligned.
    wide=p.pivot_table(
        index=["row_index","participant","timestamp","outer_fold","observed_PPGR"],
        columns="model",
        values="predicted_PPGR"
    ).reset_index()

    # Verify exactly 45 participants and paired completeness.
    if wide["participant"].nunique()!=45:
        raise RuntimeError(f"Expected 45 participants, found {wide['participant'].nunique()}")
    if wide[required_models].isna().any().any():
        raise RuntimeError("Missing paired predictions after pivot.")

    participants=np.array(sorted(wide["participant"].unique()))
    by_pid={pid:wide.index[wide["participant"]==pid].to_numpy() for pid in participants}

    # Point estimates
    point={}
    y=wide["observed_PPGR"].to_numpy(float)
    for m in required_models:
        point[m]=metrics(y,wide[m].to_numpy(float))

    contrasts={}
    for fam in ["rf","ridge"]:
        c=f"{fam}_context"
        n=f"{fam}_context_plus_logged"
        contrasts[fam]={
            "delta_RMSE_logged_minus_context":
                point[n]["RMSE"]-point[c]["RMSE"],
            "delta_MAE_logged_minus_context":
                point[n]["MAE"]-point[c]["MAE"],
            "delta_R2_logged_minus_context":
                point[n]["R2"]-point[c]["R2"],
            "delta_r_logged_minus_context":
                point[n]["Pearson_r"]-point[c]["Pearson_r"],
        }

    rng=np.random.default_rng(args.seed)
    draws=[]
    for b in range(args.n_boot):
        sampled=rng.choice(participants,size=len(participants),replace=True)
        idx=np.concatenate([by_pid[pid] for pid in sampled])

        yb=wide.loc[idx,"observed_PPGR"].to_numpy(float)
        row={"replicate":b}

        bm={}
        for m in required_models:
            pred=wide.loc[idx,m].to_numpy(float)
            bm[m]=metrics(yb,pred)
            for met,val in bm[m].items():
                row[f"{m}_{met}"]=val

        for fam in ["rf","ridge"]:
            c=f"{fam}_context"
            n=f"{fam}_context_plus_logged"
            row[f"{fam}_delta_RMSE"]=bm[n]["RMSE"]-bm[c]["RMSE"]
            row[f"{fam}_delta_MAE"]=bm[n]["MAE"]-bm[c]["MAE"]
            row[f"{fam}_delta_R2"]=bm[n]["R2"]-bm[c]["R2"]
            row[f"{fam}_delta_r"]=bm[n]["Pearson_r"]-bm[c]["Pearson_r"]

        draws.append(row)

    boot=pd.DataFrame(draws)

    summary_rows=[]
    for m in required_models:
        for met in ["RMSE","MAE","R2","Pearson_r"]:
            col=f"{m}_{met}"
            summary_rows.append({
                "model":m,
                "metric":met,
                "estimate":point[m][met],
                "ci_low":float(boot[col].quantile(.025)),
                "ci_high":float(boot[col].quantile(.975)),
                "type":"model_metric"
            })

    for fam in ["rf","ridge"]:
        for met in ["RMSE","MAE","R2","r"]:
            col=f"{fam}_delta_{met}"
            est={
                "RMSE":contrasts[fam]["delta_RMSE_logged_minus_context"],
                "MAE":contrasts[fam]["delta_MAE_logged_minus_context"],
                "R2":contrasts[fam]["delta_R2_logged_minus_context"],
                "r":contrasts[fam]["delta_r_logged_minus_context"],
            }[met]
            summary_rows.append({
                "model":fam,
                "metric":f"Delta {met} (logged - context)",
                "estimate":est,
                "ci_low":float(boot[col].quantile(.025)),
                "ci_high":float(boot[col].quantile(.975)),
                "type":"paired_participant_cluster_contrast"
            })

    outdir=root/"CGMacros_Stage1A2_Bootstrap"
    outdir.mkdir(parents=True,exist_ok=True)

    pd.DataFrame(summary_rows).to_csv(outdir/"bootstrap_summary.csv",index=False)
    boot.to_csv(outdir/"bootstrap_draws.csv",index=False)

    key={
        "n_participants":int(len(participants)),
        "n_meals":int(len(wide)),
        "n_boot":args.n_boot,
        "seed":args.seed,
        "bootstrap_unit":"participant",
        "rf":{
            "context_RMSE":point["rf_context"]["RMSE"],
            "context_plus_logged_RMSE":point["rf_context_plus_logged"]["RMSE"],
            "delta_RMSE_logged_minus_context":
                contrasts["rf"]["delta_RMSE_logged_minus_context"],
            "delta_RMSE_95CI":[
                float(boot["rf_delta_RMSE"].quantile(.025)),
                float(boot["rf_delta_RMSE"].quantile(.975))
            ],
            "delta_MAE_logged_minus_context":
                contrasts["rf"]["delta_MAE_logged_minus_context"],
            "delta_MAE_95CI":[
                float(boot["rf_delta_MAE"].quantile(.025)),
                float(boot["rf_delta_MAE"].quantile(.975))
            ]
        },
        "ridge":{
            "context_RMSE":point["ridge_context"]["RMSE"],
            "context_plus_logged_RMSE":point["ridge_context_plus_logged"]["RMSE"],
            "delta_RMSE_logged_minus_context":
                contrasts["ridge"]["delta_RMSE_logged_minus_context"],
            "delta_RMSE_95CI":[
                float(boot["ridge_delta_RMSE"].quantile(.025)),
                float(boot["ridge_delta_RMSE"].quantile(.975))
            ]
        }
    }

    (outdir/"stage1A2_key_results.json").write_text(
        json.dumps(key,indent=2,ensure_ascii=False),encoding="utf-8"
    )

    print(json.dumps(key,indent=2,ensure_ascii=False))
    print("\nWrote:",outdir)

if __name__=="__main__":
    main()
