from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import pearsonr

TARGETS=["carb_g","kcal","fat_g","protein_g"]

def calc(y,p):
    out={}
    for j,t in enumerate(TARGETS):
        yt=y[:,j]; pt=p[:,j]
        out[t]={
            "MAE": float(mean_absolute_error(yt,pt)),
            "RMSE": float(np.sqrt(mean_squared_error(yt,pt))),
            "R2": float(r2_score(yt,pt)),
            "Pearson_r": float(pearsonr(yt,pt).statistic)
                if np.std(pt)>0 and np.std(yt)>0 else np.nan
        }
    return out

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root", default=r"D:\DigitalDiet\Nutrition5k")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20260924)
    args=ap.parse_args()

    root=Path(args.root)
    manifest=pd.read_csv(root/"Stage1_1"/"stage1_manifest.csv")
    pred=pd.read_csv(root/"Stage1_1"/"FINAL_TEST"/"test_predictions.csv")

    test_meta=manifest.loc[
        manifest.official_split=="test", ["dish_id","recipe_group"]
    ]
    d=pred.merge(test_meta, on="dish_id", how="left", validate="one_to_one")
    if d["recipe_group"].isna().any():
        raise RuntimeError("Some test predictions could not be linked to recipe_group.")

    train=manifest[manifest.official_split=="train"]
    train_mean=train[TARGETS].mean().values.astype(float)

    y=np.column_stack([d[f"true_{t}"].to_numpy(float) for t in TARGETS])
    p=np.column_stack([d[f"pred_{t}"].to_numpy(float) for t in TARGETS])
    p0=np.tile(train_mean,(len(d),1))

    groups=d["recipe_group"].astype(str).to_numpy()
    unique_groups=np.unique(groups)
    group_to_idx={g:np.where(groups==g)[0] for g in unique_groups}

    point_model=calc(y,p)
    point_mean=calc(y,p0)

    rng=np.random.default_rng(args.seed)
    rows=[]
    for b in range(args.n_boot):
        sampled=rng.choice(unique_groups,size=len(unique_groups),replace=True)
        idx=np.concatenate([group_to_idx[g] for g in sampled])
        mb=calc(y[idx],p[idx])
        bb=calc(y[idx],p0[idx])
        row={"replicate":b}
        for t in TARGETS:
            for m in ["MAE","RMSE","R2","Pearson_r"]:
                row[f"{t}_{m}_model"]=mb[t][m]
                row[f"{t}_{m}_mean"]=bb[t][m]
            row[f"{t}_delta_RMSE"]=mb[t]["RMSE"]-bb[t]["RMSE"]
            row[f"{t}_delta_MAE"]=mb[t]["MAE"]-bb[t]["MAE"]
        rows.append(row)

    boot=pd.DataFrame(rows)

    summary_rows=[]
    for t in TARGETS:
        for m in ["MAE","RMSE","R2","Pearson_r"]:
            col=f"{t}_{m}_model"
            summary_rows.append({
                "target":t,
                "metric":m,
                "estimate":point_model[t][m],
                "ci_low":float(boot[col].quantile(.025)),
                "ci_high":float(boot[col].quantile(.975)),
                "comparison":"ResNet50"
            })
        for m in ["MAE","RMSE"]:
            col=f"{t}_delta_{m}"
            summary_rows.append({
                "target":t,
                "metric":f"Delta {m} (ResNet50 - mean)",
                "estimate":point_model[t][m]-point_mean[t][m],
                "ci_low":float(boot[col].quantile(.025)),
                "ci_high":float(boot[col].quantile(.975)),
                "comparison":"paired recipe-cluster bootstrap"
            })

    out=root/"Stage1_2"/"A_BOOTSTRAP"
    out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(summary_rows).to_csv(out/"bootstrap_summary.csv",index=False)
    boot.to_csv(out/"bootstrap_draws.csv",index=False)

    key={
        "n_test":int(len(d)),
        "n_recipe_groups":int(len(unique_groups)),
        "n_boot":args.n_boot,
        "seed":args.seed,
        "carb_RMSE":point_model["carb_g"]["RMSE"],
        "carb_RMSE_95CI":[
            float(boot["carb_g_RMSE_model"].quantile(.025)),
            float(boot["carb_g_RMSE_model"].quantile(.975))
        ],
        "mean_baseline_carb_RMSE":point_mean["carb_g"]["RMSE"],
        "delta_carb_RMSE_ResNet_minus_mean":
            point_model["carb_g"]["RMSE"]-point_mean["carb_g"]["RMSE"],
        "delta_carb_RMSE_95CI":[
            float(boot["carb_g_delta_RMSE"].quantile(.025)),
            float(boot["carb_g_delta_RMSE"].quantile(.975))
        ]
    }
    (out/"bootstrap_key_results.json").write_text(
        json.dumps(key,indent=2),encoding="utf-8"
    )
    print(json.dumps(key,indent=2))
    print("Wrote:",out)

if __name__=="__main__":
    main()
