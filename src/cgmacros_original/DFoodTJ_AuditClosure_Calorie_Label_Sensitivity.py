
from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import pearsonr, spearmanr

def norm_id(x, width=6):
    if pd.isna(x):
        return None
    s=str(x).strip()
    if s.endswith(".0"):
        s=s[:-2]
    return s.zfill(width)

def metrics(y,p):
    y=np.asarray(y,float); p=np.asarray(p,float)
    slope,intercept=np.polyfit(p,y,1) if np.std(p)>0 else (np.nan,np.nan)
    return {
        "n":int(len(y)),
        "MAE":float(mean_absolute_error(y,p)),
        "RMSE":float(np.sqrt(mean_squared_error(y,p))),
        "R2":float(r2_score(y,p)),
        "Pearson_r":float(pearsonr(y,p).statistic) if np.std(y)>0 and np.std(p)>0 else np.nan,
        "Spearman_rho":float(spearmanr(y,p).statistic) if np.std(y)>0 and np.std(p)>0 else np.nan,
        "calibration_slope_true_on_pred":float(slope),
        "calibration_intercept_true_on_pred":float(intercept),
        "mean_true":float(np.mean(y)),
        "mean_pred":float(np.mean(p)),
        "mean_bias_pred_minus_true":float(np.mean(p-y)),
    }

def patient_safe_affine(df, target_col, pred_col):
    groups=df["patient_id"].astype(str).to_numpy()
    x=df[[pred_col]].to_numpy(float)
    y=df[target_col].to_numpy(float)
    out=np.full(len(df),np.nan,float)
    folds=[]
    cv=GroupKFold(n_splits=5)
    for fold,(tr,te) in enumerate(cv.split(x,y,groups),1):
        if set(groups[tr]) & set(groups[te]):
            raise RuntimeError(f"Patient leakage in fold {fold}")
        m=LinearRegression().fit(x[tr],y[tr])
        out[te]=m.predict(x[te])
        folds.append({
            "fold":fold,
            "n_train_images":int(len(tr)),
            "n_test_images":int(len(te)),
            "n_train_patients":int(len(np.unique(groups[tr]))),
            "n_test_patients":int(len(np.unique(groups[te]))),
            "slope":float(m.coef_[0]),
            "intercept":float(m.intercept_)
        })
    if np.isnan(out).any():
        raise RuntimeError("Missing OOF recalibrated calorie predictions.")
    return out,pd.DataFrame(folds)

def cluster_boot(df, cluster_col, truth_col, raw_col, recal_col, n_boot, seed):
    clusters=np.array(sorted(df[cluster_col].astype(str).unique()))
    idxs={c:df.index[df[cluster_col].astype(str)==c].to_numpy() for c in clusters}
    rng=np.random.default_rng(seed)
    rows=[]
    for b in range(n_boot):
        sampled=rng.choice(clusters,size=len(clusters),replace=True)
        ix=np.concatenate([idxs[c] for c in sampled])
        z=df.loc[ix]
        y=z[truth_col].to_numpy(float)
        raw=z[raw_col].to_numpy(float)
        recal=z[recal_col].to_numpy(float)
        mr=metrics(y,raw); mc=metrics(y,recal)
        rows.append({
            "replicate":b,
            "raw_RMSE":mr["RMSE"],
            "recal_RMSE":mc["RMSE"],
            "RMSE_improvement_raw_minus_recal":mr["RMSE"]-mc["RMSE"],
            "raw_R2":mr["R2"],
            "recal_R2":mc["R2"],
            "delta_R2_recal_minus_raw":mc["R2"]-mr["R2"]
        })
    return pd.DataFrame(rows)

def analyze(df, cohort, truth_col, truth_label, n_boot, seed):
    z=df.copy()
    recal_col=f"recal_kcal__{truth_label}"
    z[recal_col],folds=patient_safe_affine(z,truth_col,"pred_kcal")
    folds["cohort"]=cohort
    folds["truth_label"]=truth_label

    raw=metrics(z[truth_col],z["pred_kcal"])
    recal=metrics(z[truth_col],z[recal_col])

    bc=cluster_boot(
        z,"external_validation_cluster_id",truth_col,"pred_kcal",recal_col,n_boot,seed
    )
    bp=cluster_boot(
        z,"patient_id",truth_col,"pred_kcal",recal_col,n_boot,seed+100000
    )

    result={
        "raw_zero_shot":raw,
        "patient_safe_affine_recalibrated":recal,
        "RMSE_improvement_raw_minus_recal":raw["RMSE"]-recal["RMSE"],
        "RMSE_improvement_95CI_composition_cluster":[
            float(bc["RMSE_improvement_raw_minus_recal"].quantile(.025)),
            float(bc["RMSE_improvement_raw_minus_recal"].quantile(.975))
        ],
        "RMSE_improvement_95CI_patient_cluster":[
            float(bp["RMSE_improvement_raw_minus_recal"].quantile(.025)),
            float(bp["RMSE_improvement_raw_minus_recal"].quantile(.975))
        ],
        "delta_R2_recal_minus_raw":recal["R2"]-raw["R2"]
    }
    return z,result,folds,bc,bp

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",default=r"D:\DigitalDiet\Nutrition5k\raw\DFoodTJ-F-Nutr")
    ap.add_argument("--n-boot",type=int,default=5000)
    ap.add_argument("--seed",type=int,default=20260928)
    args=ap.parse_args()

    root=Path(args.root)
    stage1=root/"DFoodTJ_Stage1_ZeroShot_ExternalValidation"
    p_path=stage1/"PRIMARY_zero_shot_predictions.csv"
    s_path=stage1/"SENSITIVITY_zero_shot_predictions.csv"
    truth_path=root/"truth"/"truth.xls"
    if not truth_path.exists():
        truth_path=root/"truth.xls"

    for p in [p_path,s_path,truth_path]:
        if not p.exists():
            raise FileNotFoundError(p)

    official=pd.read_excel(truth_path)
    id_col="Image ID" if "Image ID" in official.columns else "图片编号"
    kcal_col="Calorie (kcal)" if "Calorie (kcal)" in official.columns else "热量(kcal)"
    official=official[[id_col,kcal_col]].copy()
    official["image_id"]=official[id_col].map(norm_id)
    official["kcal_official"]=pd.to_numeric(official[kcal_col],errors="coerce")
    official=official[["image_id","kcal_official"]]

    outputs={}
    allfolds=[]; allboots=[]
    outdir=root/"DFoodTJ_AuditClosure_Calorie_Label_Sensitivity"
    outdir.mkdir(parents=True,exist_ok=True)

    for k,(cohort,path) in enumerate([
        ("primary_unique_hash",p_path),
        ("sensitivity_consistent_dedup",s_path)
    ]):
        d=pd.read_csv(path,low_memory=False)
        d["image_id"]=d["image_id"].map(norm_id)
        d=d.merge(official,on="image_id",how="left",validate="one_to_one")
        if d["kcal_official"].isna().any():
            raise RuntimeError(f"{cohort}: missing official calorie labels.")

        d["kcal_aggregated_raw"]=pd.to_numeric(d["kcal"],errors="coerce")
        diff=(d["kcal_aggregated_raw"]-d["kcal_official"]).abs()

        label_a="aggregated_raw"
        a,a_res,a_f,a_bc,a_bp=analyze(
            d,cohort,"kcal_aggregated_raw",label_a,args.n_boot,args.seed+k*1000000
        )
        label_b="official_truth_xls"
        b,b_res,b_f,b_bc,b_bp=analyze(
            d,cohort,"kcal_official",label_b,args.n_boot,args.seed+k*1000000+500000
        )

        # Compare zero-shot metrics directly across the two label definitions.
        outputs[cohort]={
            "n_images":int(len(d)),
            "n_images_with_calorie_label_difference_gt_0_01":int((diff>0.01).sum()),
            "max_abs_calorie_label_difference":float(diff.max()),
            "aggregated_raw":a_res,
            "official_truth_xls":b_res,
            "label_definition_effect_on_raw_zero_shot":{
                "delta_RMSE_official_minus_aggregated":
                    b_res["raw_zero_shot"]["RMSE"]-a_res["raw_zero_shot"]["RMSE"],
                "delta_MAE_official_minus_aggregated":
                    b_res["raw_zero_shot"]["MAE"]-a_res["raw_zero_shot"]["MAE"],
                "delta_R2_official_minus_aggregated":
                    b_res["raw_zero_shot"]["R2"]-a_res["raw_zero_shot"]["R2"],
                "delta_Pearson_r_official_minus_aggregated":
                    b_res["raw_zero_shot"]["Pearson_r"]-a_res["raw_zero_shot"]["Pearson_r"],
            },
            "label_definition_effect_on_recalibrated":{
                "delta_RMSE_official_minus_aggregated":
                    b_res["patient_safe_affine_recalibrated"]["RMSE"]-
                    a_res["patient_safe_affine_recalibrated"]["RMSE"],
                "delta_R2_official_minus_aggregated":
                    b_res["patient_safe_affine_recalibrated"]["R2"]-
                    a_res["patient_safe_affine_recalibrated"]["R2"],
            }
        }

        d.to_csv(outdir/f"{cohort}_calorie_label_comparison.csv",index=False,encoding="utf-8-sig")
        for f in [a_f,b_f]:
            allfolds.append(f)
        for df_boot,label,unit in [
            (a_bc,label_a,"composition_cluster"),(a_bp,label_a,"patient"),
            (b_bc,label_b,"composition_cluster"),(b_bp,label_b,"patient")
        ]:
            q=df_boot.copy()
            q["cohort"]=cohort
            q["truth_label"]=label
            q["bootstrap_unit"]=unit
            allboots.append(q)

    pd.concat(allfolds,ignore_index=True).to_csv(
        outdir/"calorie_affine_fold_coefficients.csv",index=False
    )
    pd.concat(allboots,ignore_index=True).to_csv(
        outdir/"calorie_bootstrap_draws.csv",index=False
    )

    result={
        "purpose":"Audit closure sensitivity for the four DFood-TJ calorie annotation inconsistencies.",
        "primary_label_recommendation":"Use official truth.xls image-level calorie label for manuscript reporting; retain aggregated truth_raw label as sensitivity.",
        "carbohydrate_fat_protein_fiber_status":"Already reconciled exactly; no rerun required.",
        "results":outputs
    }
    (outdir/"DFoodTJ_calorie_label_sensitivity_results.json").write_text(
        json.dumps(result,indent=2,ensure_ascii=False),encoding="utf-8"
    )

    compact={}
    for cohort,v in outputs.items():
        compact[cohort]={
            "n_images":v["n_images"],
            "n_label_differences_gt_0_01":v["n_images_with_calorie_label_difference_gt_0_01"],
            "raw_aggregated_RMSE":v["aggregated_raw"]["raw_zero_shot"]["RMSE"],
            "raw_official_RMSE":v["official_truth_xls"]["raw_zero_shot"]["RMSE"],
            "raw_delta_RMSE_official_minus_aggregated":
                v["label_definition_effect_on_raw_zero_shot"]["delta_RMSE_official_minus_aggregated"],
            "recal_aggregated_RMSE":
                v["aggregated_raw"]["patient_safe_affine_recalibrated"]["RMSE"],
            "recal_official_RMSE":
                v["official_truth_xls"]["patient_safe_affine_recalibrated"]["RMSE"],
            "recal_delta_RMSE_official_minus_aggregated":
                v["label_definition_effect_on_recalibrated"]["delta_RMSE_official_minus_aggregated"]
        }

    print(json.dumps(compact,indent=2,ensure_ascii=False))
    print("\nWrote:",outdir)

if __name__=="__main__":
    main()
