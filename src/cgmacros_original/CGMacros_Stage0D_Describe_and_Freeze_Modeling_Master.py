
from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd

def desc(s):
    s=pd.to_numeric(s,errors="coerce").dropna()
    return {
        "n":int(len(s)),
        "mean":float(s.mean()),
        "sd":float(s.std(ddof=1)),
        "median":float(s.median()),
        "p05":float(s.quantile(.05)),
        "p25":float(s.quantile(.25)),
        "p75":float(s.quantile(.75)),
        "p95":float(s.quantile(.95)),
        "min":float(s.min()),
        "max":float(s.max()),
        "skew":float(s.skew())
    }

def norm_pid(x):
    return f"CGMacros-{int(x):03d}"

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",default=r"D:\DigitalDiet\Nutrition5k\raw\CGMacros")
    args=ap.parse_args()
    root=Path(args.root)

    primary_path=root/"CGMacros_Stage0C_Frozen"/"primary_analysis_master.csv"
    bio_path=root/"bio.csv"
    if not primary_path.exists():
        raise FileNotFoundError(primary_path)
    if not bio_path.exists():
        raise FileNotFoundError(bio_path)

    d=pd.read_csv(primary_path,low_memory=False)
    bio=pd.read_csv(bio_path,encoding="utf-8-sig",low_memory=False)
    bio.columns=[str(c).strip() for c in bio.columns]
    if "subject" not in bio.columns:
        raise RuntimeError("bio.csv has no subject column.")
    bio["participant"]=bio["subject"].map(norm_pid)

    if len(d)!=1378 or d["participant"].nunique()!=45:
        raise RuntimeError(f"Unexpected frozen primary cohort: n={len(d)}, participants={d['participant'].nunique()}")

    # Minimal participant context kept for the primary logged-vs-image comparison.
    keep_bio=[
        "participant","Age","Gender","BMI","A1c PDL (Lab)","Fasting GLU - PDL (Lab)"
    ]
    modeling=d.merge(bio[keep_bio],on="participant",how="left",validate="many_to_one")
    if modeling[keep_bio[1:]].isna().any().any():
        raise RuntimeError("Missing participant context after bio linkage.")

    modeling["timestamp"]=pd.to_datetime(modeling["timestamp"],errors="coerce")
    modeling["meal_hour"]=modeling["timestamp"].dt.hour + modeling["timestamp"].dt.minute/60
    modeling["meal_hour_sin"]=np.sin(2*np.pi*modeling["meal_hour"]/24)
    modeling["meal_hour_cos"]=np.cos(2*np.pi*modeling["meal_hour"]/24)

    # Frozen outcome representations
    modeling["PPGR_primary_raw"]=pd.to_numeric(modeling["Libre_iAUC0_120_positive"],errors="coerce")
    modeling["PPGR_sqrt_sensitivity"]=np.sqrt(modeling["PPGR_primary_raw"].clip(lower=0))
    modeling["PPGR_signed_sensitivity"]=pd.to_numeric(modeling["Libre_iAUC0_120_signed"],errors="coerce")

    # Frozen nutrition-QC sensitivity
    modeling["nutrition_qc_clean"]=~(
        modeling["any_source_range_flag"].astype(bool)
        | modeling["severe_energy_consistency_flag"].astype(bool)
    )

    # Verify image uniqueness and meal uniqueness
    if modeling["image_resolved_path"].duplicated().any():
        raise RuntimeError("Duplicate primary meal-start image path detected.")
    if modeling[["participant","timestamp"]].duplicated().any():
        raise RuntimeError("Duplicate participant + meal timestamp detected.")

    outdir=root/"CGMacros_Stage0D_Frozen"
    outdir.mkdir(parents=True,exist_ok=True)
    modeling.to_csv(outdir/"primary_modeling_master.csv",index=False)

    # Descriptive summaries
    vars_to_describe=[
        "PPGR_primary_raw","PPGR_signed_sensitivity","Libre_baseline",
        "Calories","Carbs","Protein","Fat","Fiber",
        "Age","BMI","A1c PDL (Lab)","Fasting GLU - PDL (Lab)"
    ]
    summary={v:desc(modeling[v]) for v in vars_to_describe}

    target=modeling["PPGR_primary_raw"]
    summary["PPGR_primary_zero_count"]=int((target==0).sum())
    summary["PPGR_primary_zero_fraction"]=float((target==0).mean())
    summary["PPGR_sqrt_skew"]=float(modeling["PPGR_sqrt_sensitivity"].skew())
    summary["n_nutrition_qc_clean"]=int(modeling["nutrition_qc_clean"].sum())
    summary["n_nutrition_qc_flagged"]=int((~modeling["nutrition_qc_clean"]).sum())
    summary["n_unique_images"]=int(modeling["image_resolved_path"].nunique())
    summary["n_unique_meals"]=int(modeling[["participant","timestamp"]].drop_duplicates().shape[0])

    (outdir/"stage0D_descriptive_summary.json").write_text(
        json.dumps(summary,indent=2,ensure_ascii=False),encoding="utf-8"
    )

    # participant summary
    psummary=modeling.groupby("participant").agg(
        n_meals=("participant","size"),
        PPGR_mean=("PPGR_primary_raw","mean"),
        PPGR_median=("PPGR_primary_raw","median"),
        PPGR_sd=("PPGR_primary_raw","std"),
        carb_mean=("Carbs","mean"),
        baseline_glucose_mean=("Libre_baseline","mean"),
        n_qc_clean=("nutrition_qc_clean","sum")
    ).reset_index()
    psummary.to_csv(outdir/"participant_summary.csv",index=False)

    # meal-type summary
    mts=[]
    for mt,g in modeling.groupby("meal_type_norm"):
        x=desc(g["PPGR_primary_raw"])
        x["meal_type"]=mt
        mts.append(x)
    pd.DataFrame(mts).to_csv(outdir/"meal_type_PPGR_summary.csv",index=False)

    # Frozen feature registry for the next modeling stage.
    registry={
        "primary_outcome":{
            "column":"PPGR_primary_raw",
            "definition":"Libre positive incremental AUC, 0-120 min, mg/dL*min",
            "transform":"none"
        },
        "outcome_sensitivities":[
            {"column":"PPGR_sqrt_sensitivity","definition":"sqrt(primary positive iAUC)"},
            {"column":"PPGR_signed_sensitivity","definition":"signed incremental AUC 0-120 min"}
        ],
        "common_context_primary":[
            "Libre_baseline",
            "meal_type_norm",
            "Age",
            "Gender",
            "BMI",
            "A1c PDL (Lab)",
            "meal_hour_sin",
            "meal_hour_cos"
        ],
        "logged_nutrition_primary":[
            "Calories","Carbs","Protein","Fat"
        ],
        "excluded_from_primary_nutrition_vector":[
            "Fiber"
        ],
        "fiber_exclusion_reason":"The frozen Nutrition5k image model predicts Calories/Carbs/Protein/Fat, not Fiber. Excluding Fiber keeps logged-vs-image nutrition directly comparable.",
        "primary_comparison":"Same PPGR model and same common context; replace logged Calories/Carbs/Protein/Fat with image-derived estimates.",
        "wearable_rule":"Pre-meal wearable features are an incremental analysis, not part of the primary nutrition-source contrast.",
        "primary_validation":"participant-level grouped nested cross-validation; no meals from an outer-test participant may enter training or tuning.",
        "primary_metrics":[
            "RMSE in original PPGR units",
            "MAE",
            "R2",
            "Pearson r",
            "calibration slope/intercept"
        ],
        "primary_contrast_metric":"Delta RMSE = RMSE_image-derived nutrition - RMSE_logged nutrition",
        "prespecified_sensitivities":[
            "nutrition_qc_clean only",
            "previous meal gap >=120 min",
            "main meals only (breakfast/lunch/dinner)",
            "paired Dexcom outcome",
            "sqrt-transformed positive iAUC",
            "signed iAUC"
        ]
    }
    (outdir/"stage0D_feature_registry.json").write_text(
        json.dumps(registry,indent=2,ensure_ascii=False),encoding="utf-8"
    )

    protocol=f"""CGMacros Stage 0D — FROZEN MODELING DEFINITIONS

Primary cohort:
- 1378 meals
- 45 participants
- one unique meal-start image per meal

PRIMARY OUTCOME
- Libre positive incremental AUC from 0 to 120 min
- original units (mg/dL*min)
- NO transformation in the primary analysis
Reason: the scientific estimand and primary comparison are defined in interpretable original units.
The distribution is right-skewed, so sqrt-positive-iAUC is prespecified as a sensitivity analysis.

PRIMARY LOGGED-NUTRITION VECTOR
- Calories
- Carbs
- Protein
- Fat

Fiber is excluded from the primary nutrition-source comparison because the frozen Nutrition5k image model does not estimate fiber.

COMMON CONTEXT
- Libre baseline glucose
- meal type
- Age
- Gender
- BMI
- HbA1c
- cyclic meal time (sin/cos)

PRIMARY CONTRAST
Use the SAME PPGR model and SAME common context.
Only replace:
logged Calories/Carbs/Protein/Fat
with
image-derived Calories/Carbs/Protein/Fat.

VALIDATION
Participant-level grouped nested CV.
No meals from an outer-test participant may be used in training, preprocessing, hyperparameter tuning, or calibration.

PRIMARY METRIC
Delta RMSE = RMSE_image - RMSE_logged.
Positive Delta RMSE means image-derived nutrition degrades PPGR prediction.

SUPPORTING METRICS
MAE, R2, Pearson r, calibration slope/intercept.

PRE-SPECIFIED SENSITIVITIES
- clean nutrition QC subset
- >=120-min gap from previous meal
- main meals only
- Dexcom paired outcome
- sqrt positive iAUC
- signed iAUC

Wearables are NOT part of the primary contrast; they are added later as an incremental analysis.
"""
    (outdir/"00_STAGE0D_FROZEN_MODELING_PROTOCOL.txt").write_text(protocol,encoding="utf-8")

    key={
        "n_meals":int(len(modeling)),
        "n_participants":int(modeling["participant"].nunique()),
        "n_unique_images":int(modeling["image_resolved_path"].nunique()),
        "PPGR_raw_skew":float(modeling["PPGR_primary_raw"].skew()),
        "PPGR_sqrt_skew":float(modeling["PPGR_sqrt_sensitivity"].skew()),
        "PPGR_zero_n":int((modeling["PPGR_primary_raw"]==0).sum()),
        "PPGR_zero_fraction":float((modeling["PPGR_primary_raw"]==0).mean()),
        "n_nutrition_qc_clean":int(modeling["nutrition_qc_clean"].sum())
    }
    print(json.dumps(key,indent=2))
    print("\nWrote:",outdir)

if __name__=="__main__":
    main()
