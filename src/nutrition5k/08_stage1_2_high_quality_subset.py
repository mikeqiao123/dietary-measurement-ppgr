
from pathlib import Path
import argparse, json
import numpy as np, pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

TARGETS=["carb_g","kcal","fat_g","protein_g"]

def get_metrics(d):
    out={}
    for t in TARGETS:
        y=d[f"true_{t}"].to_numpy(float); p=d[f"pred_{t}"].to_numpy(float)
        out[t]={
            "MAE":float(mean_absolute_error(y,p)),
            "RMSE":float(np.sqrt(mean_squared_error(y,p))),
            "R2":float(r2_score(y,p)),
            "Pearson_r":float(pearsonr(y,p).statistic) if np.std(p)>0 and np.std(y)>0 else np.nan
        }
    return out

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",default=r"D:\DigitalDiet\Nutrition5k")
    ap.add_argument("--quality-candidates",default=None)
    a=ap.parse_args()
    root=Path(a.root)
    pred=pd.read_csv(root/"Stage1_1"/"FINAL_TEST"/"test_predictions.csv")
    if a.quality_candidates:
        qpath=Path(a.quality_candidates)
    else:
        hits=list(root.rglob("focused_quality_review_candidates.csv"))
        if not hits:
            raise FileNotFoundError("focused_quality_review_candidates.csv not found; use --quality-candidates FULL_PATH")
        qpath=hits[0]
    q=pd.read_csv(qpath)
    flagged=set(q["dish_id"].astype(str))
    pred["quality_flagged"]=pred["dish_id"].astype(str).isin(flagged)
    high=pred[~pred["quality_flagged"]].copy()
    m0=get_metrics(pred); m1=get_metrics(high)
    out=root/"Stage1_2"/"D_HIGH_QUALITY_TEST"; out.mkdir(parents=True,exist_ok=True)
    high.to_csv(out/"high_quality_test_predictions.csv",index=False)
    (out/"high_quality_metrics.json").write_text(json.dumps(m1,indent=2),encoding="utf-8")
    summary={
        "official_test_n":int(len(pred)),
        "flagged_test_n":int(pred["quality_flagged"].sum()),
        "high_quality_test_n":int(len(high)),
        "primary_carb_RMSE":float(m0["carb_g"]["RMSE"]),
        "high_quality_carb_RMSE":float(m1["carb_g"]["RMSE"]),
        "delta_RMSE_high_quality_minus_primary":float(m1["carb_g"]["RMSE"]-m0["carb_g"]["RMSE"])
    }
    (out/"high_quality_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps(summary,indent=2))

if __name__=="__main__":
    main()
