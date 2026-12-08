
from pathlib import Path
import argparse, json, re
import numpy as np
import pandas as pd

# NumPy compatibility: np.trapz was removed in newer NumPy versions.
if hasattr(np, "trapezoid"):
    _trapezoid = np.trapezoid
else:
    _trapezoid = np.trapz

def normalize_meal_type(x):
    s=str(x).strip().lower()
    if s in {"snacks","snack 1"}:
        return "snack"
    return s

def participant_csv(root, pid):
    pdir=root/pid
    hits=list(pdir.glob("*.csv"))
    if len(hits)!=1:
        raise RuntimeError(f"{pid}: expected exactly one participant CSV, found {len(hits)}")
    return hits[0]

def cgm_quality_from_audit(d, sensor):
    n=pd.to_numeric(d[f"{sensor}_post120_n"],errors="coerce").fillna(0)
    first=pd.to_numeric(d[f"{sensor}_post120_first_offset"],errors="coerce")
    last=pd.to_numeric(d[f"{sensor}_post120_last_offset"],errors="coerce")
    maxgap=pd.to_numeric(d[f"{sensor}_post120_max_gap_min"],errors="coerce")
    base=pd.to_numeric(d[f"{sensor}_baseline_nearest"],errors="coerce")
    boff=pd.to_numeric(d[f"{sensor}_baseline_offset_min"],errors="coerce")
    # Data are already linearly interpolated by the dataset authors to a 1-min grid.
    # We therefore use coverage of that released 1-min series, not native sensor sample counts.
    return (
        base.notna()
        & (boff==0)
        & (n>=109)          # >=90% of 121 expected minute-level points
        & (first<=1)
        & (last>=115)
        & (maxgap<=10)
    )

def extract_outcomes(raw, t0, sensor):
    x=raw[["Timestamp",sensor]].copy()
    x["Timestamp"]=pd.to_datetime(x["Timestamp"],errors="coerce")
    x[sensor]=pd.to_numeric(x[sensor],errors="coerce")
    x=x.dropna(subset=["Timestamp"]).sort_values("Timestamp")

    at0=x.loc[x["Timestamp"]==t0, sensor].dropna()
    if len(at0)==0:
        return dict(baseline=np.nan,AUC0_120=np.nan,iAUC0_120_signed=np.nan,
                    iAUC0_120_positive=np.nan,n_points=0,first_offset=np.nan,
                    last_offset=np.nan,max_gap=np.nan)

    baseline=float(at0.iloc[0])
    w=x[(x["Timestamp"]>=t0)&(x["Timestamp"]<=t0+pd.Timedelta(minutes=120))].dropna(subset=[sensor]).copy()
    if len(w)==0:
        return dict(baseline=baseline,AUC0_120=np.nan,iAUC0_120_signed=np.nan,
                    iAUC0_120_positive=np.nan,n_points=0,first_offset=np.nan,
                    last_offset=np.nan,max_gap=np.nan)

    mins=(w["Timestamp"]-t0).dt.total_seconds().to_numpy()/60.0
    gl=w[sensor].to_numpy(float)
    order=np.argsort(mins)
    mins=mins[order]; gl=gl[order]

    if len(mins)>=2:
        gaps=np.diff(mins)
        max_gap=float(np.max(gaps))
        auc=float(_trapezoid(gl,mins))
        signed=float(_trapezoid(gl-baseline,mins))
        positive=float(_trapezoid(np.maximum(gl-baseline,0.0),mins))
    else:
        max_gap=np.nan
        auc=signed=positive=np.nan

    return dict(
        baseline=baseline,
        AUC0_120=auc,
        iAUC0_120_signed=signed,
        iAUC0_120_positive=positive,
        n_points=int(len(gl)),
        first_offset=float(mins[0]),
        last_offset=float(mins[-1]),
        max_gap=max_gap
    )

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",default=r"D:\DigitalDiet\Nutrition5k\raw\CGMacros")
    ap.add_argument("--audit",default=None,
                    help="Path to meal_candidate_master_audit.csv. Defaults to CGMacros_Stage0B_Audit under root.")
    args=ap.parse_args()

    root=Path(args.root)
    audit_path=Path(args.audit) if args.audit else root/"CGMacros_Stage0B_Audit"/"meal_candidate_master_audit.csv"
    if not audit_path.exists():
        raise FileNotFoundError(audit_path)

    d=pd.read_csv(audit_path,low_memory=False)
    d["timestamp"]=pd.to_datetime(d["timestamp"],errors="coerce")

    # TRUE eating-event starts:
    # rows carrying the meal annotation/macronutrients. Image-only rows are after-meal/additional photos.
    meals=d[d["flag_nutrient"].astype(bool)].copy()
    meals=meals.sort_values(["participant","timestamp"]).reset_index(drop=True)
    meals["meal_type_norm"]=meals["meal_type"].map(normalize_meal_type)

    meals["prev_meal_gap_min"]=meals.groupby("participant")["timestamp"].diff().dt.total_seconds()/60.0
    meals["next_meal_gap_min"]=-meals.groupby("participant")["timestamp"].diff(-1).dt.total_seconds()/60.0

    meals["libre_quality_pass"]=cgm_quality_from_audit(meals,"Libre GL")
    meals["dexcom_quality_pass"]=cgm_quality_from_audit(meals,"Dexcom GL")

    meals["start_image_pass"]=meals["image_resolved"].astype(bool)
    meals["no_next_meal_120"]=meals["next_meal_gap_min"].isna() | (meals["next_meal_gap_min"]>=120)
    meals["no_prev_meal_120"]=meals["prev_meal_gap_min"].isna() | (meals["prev_meal_gap_min"]>=120)
    meals["main_meal_only"]=meals["meal_type_norm"].isin(["breakfast","lunch","dinner"])

    # Primary cohort frozen here:
    # complete logged macros + meal-start image + Libre quality + no new eating event in next 120 min.
    meals["primary_eligible"]=(
        meals["core_nutrients_complete"].astype(bool)
        & meals["start_image_pass"]
        & meals["libre_quality_pass"]
        & meals["no_next_meal_120"]
    )

    # Sensitivity flags; they DO NOT redefine the primary cohort.
    meals["sensitivity_no_prev120"]=meals["primary_eligible"] & meals["no_prev_meal_120"]
    meals["sensitivity_main_meals_only"]=meals["primary_eligible"] & meals["main_meal_only"]
    meals["paired_dexcom_available"]=meals["primary_eligible"] & meals["dexcom_quality_pass"]

    # Source-dictionary range flags: audit only, not automatic exclusions.
    documented_ranges={
        "Calories":(30,1180),
        "Carbs":(0,176),
        "Protein":(3,176),
        "Fat":(0,176),
        "Fiber":(0,176)
    }
    any_source_range_flag=np.zeros(len(meals),dtype=bool)
    for c,(lo,hi) in documented_ranges.items():
        s=pd.to_numeric(meals[c],errors="coerce")
        flag=s.isna() | (s<lo) | (s>hi)
        meals[f"{c}_source_range_flag"]=flag
        any_source_range_flag |= flag.to_numpy()
    meals["any_source_range_flag"]=any_source_range_flag

    cals=pd.to_numeric(meals["Calories"],errors="coerce")
    macro_kcal=4*pd.to_numeric(meals["Carbs"],errors="coerce") + 4*pd.to_numeric(meals["Protein"],errors="coerce") + 9*pd.to_numeric(meals["Fat"],errors="coerce")
    meals["macro_implied_kcal"]=macro_kcal
    meals["energy_consistency_rel_error"]=(cals-macro_kcal).abs()/np.maximum(cals,50)
    meals["severe_energy_consistency_flag"]=meals["energy_consistency_rel_error"]>0.50

    # Compute PPGR outcomes from raw participant CSVs.
    outcome_rows=[]
    raw_cache={}
    for idx,r in meals.iterrows():
        if not r["primary_eligible"]:
            continue
        pid=r["participant"]
        if pid not in raw_cache:
            raw=pd.read_csv(participant_csv(root,pid),encoding="utf-8-sig",low_memory=False)
            raw.columns=[str(c).strip() for c in raw.columns]
            raw_cache[pid]=raw
        raw=raw_cache[pid]
        t0=r["timestamp"]

        lib=extract_outcomes(raw,t0,"Libre GL")
        dex=extract_outcomes(raw,t0,"Dexcom GL") if "Dexcom GL" in raw.columns else {
            "baseline":np.nan,"AUC0_120":np.nan,"iAUC0_120_signed":np.nan,
            "iAUC0_120_positive":np.nan,"n_points":0,"first_offset":np.nan,
            "last_offset":np.nan,"max_gap":np.nan
        }
        row={"row_id":idx}
        for k,v in lib.items(): row[f"Libre_{k}"]=v
        for k,v in dex.items(): row[f"Dexcom_{k}"]=v
        outcome_rows.append(row)

    outcomes=pd.DataFrame(outcome_rows)
    meals=meals.reset_index().rename(columns={"index":"row_id"})
    meals=meals.merge(outcomes,on="row_id",how="left",validate="one_to_one")

    # Wearable availability flags (not required for primary PPGR cohort).
    meals["HR_pre60_adequate"]=pd.to_numeric(meals["HR_pre60_n"],errors="coerce").fillna(0)>=50
    meals["ActivityCalories_pre60_adequate"]=pd.to_numeric(
        meals["Calories (Activity)_pre60_n"],errors="coerce"
    ).fillna(0)>=50

    primary=meals[meals["primary_eligible"]].copy()

    # Final consistency checks for primary Libre outcome.
    bad_outcome=primary["Libre_iAUC0_120_positive"].isna()
    if bad_outcome.any():
        bad=primary.loc[bad_outcome,["participant","timestamp"]]
        raise RuntimeError(f"Primary eligible meals with missing Libre outcome:\n{bad.head(20)}")

    outdir=root/"CGMacros_Stage0C_Frozen"
    outdir.mkdir(parents=True,exist_ok=True)

    meals.to_csv(outdir/"all_meal_starts_with_eligibility.csv",index=False)
    primary.to_csv(outdir/"primary_analysis_master.csv",index=False)

    # Flow counts
    flow=[
        ("annotated meal starts",len(meals)),
        ("+ complete core nutrients",int(meals["core_nutrients_complete"].astype(bool).sum())),
        ("+ resolved meal-start image",int((meals["core_nutrients_complete"].astype(bool)&meals["start_image_pass"]).sum())),
        ("+ Libre 0-120 quality",int((meals["core_nutrients_complete"].astype(bool)&meals["start_image_pass"]&meals["libre_quality_pass"]).sum())),
        ("+ no next meal within 120 min = PRIMARY",int(meals["primary_eligible"].sum()))
    ]
    pd.DataFrame(flow,columns=["stage","n_meals"]).to_csv(outdir/"primary_flow.csv",index=False)

    summary={
        "primary_sensor":"Abbott FreeStyle Libre Pro",
        "primary_outcome":"positive incremental AUC 0-120 min (mg/dL*min)",
        "baseline_definition":"Libre glucose at the exact meal-start timestamp",
        "released_series_note":"CGMacros CGM series are already linearly interpolated by dataset authors to 1-minute resolution",
        "primary_cgm_quality":{
            "expected_points_0_120":121,
            "minimum_nonmissing_points":109,
            "first_point_offset_max_min":1,
            "last_point_offset_minimum_min":115,
            "maximum_internal_gap_min":10
        },
        "meal_definition":"annotated meal-start row (macronutrient/Meal Type row); image-only later rows are not separate meals",
        "image_definition":"meal-start photograph only; after-meal/additional photographs are excluded from the image input",
        "next_meal_rule":"exclude if another annotated eating event starts within 120 min",
        "previous_meal_rule":"not excluded in primary; >=120 min previous-meal gap is a sensitivity analysis",
        "snack_rule":"included in primary; breakfast/lunch/dinner-only is a sensitivity analysis",
        "n_meal_starts":int(len(meals)),
        "n_primary_meals":int(len(primary)),
        "n_primary_participants":int(primary["participant"].nunique()),
        "primary_meal_type_counts":{str(k):int(v) for k,v in primary["meal_type_norm"].value_counts().items()},
        "n_sensitivity_no_prev120":int(meals["sensitivity_no_prev120"].sum()),
        "n_sensitivity_main_meals_only":int(meals["sensitivity_main_meals_only"].sum()),
        "n_primary_with_paired_dexcom":int(meals["paired_dexcom_available"].sum()),
        "n_primary_HR_pre60_adequate":int(primary["HR_pre60_adequate"].sum()),
        "n_primary_activity_calories_pre60_adequate":int(primary["ActivityCalories_pre60_adequate"].sum()),
        "n_primary_any_source_range_flag":int(primary["any_source_range_flag"].sum()),
        "n_primary_severe_energy_consistency_flag":int(primary["severe_energy_consistency_flag"].sum())
    }
    (outdir/"stage0C_frozen_summary.json").write_text(
        json.dumps(summary,indent=2,ensure_ascii=False),encoding="utf-8"
    )

    protocol = f"""CGMacros Stage 0C FROZEN PRIMARY COHORT

Primary sensor: Libre.
Primary outcome: positive incremental AUC from meal start to 120 min.
Baseline: glucose at exact meal-start timestamp.

Primary meal inclusion:
1. Annotated meal-start row with complete Calories/Carbs/Protein/Fat.
2. Resolved image on the meal-start row.
3. Libre quality: >=109 of 121 released 1-min points from 0-120 min,
   first point <=1 min, last point >=115 min, max internal gap <=10 min,
   and exact meal-start glucose available.
4. No subsequent annotated eating event begins within 120 min.

Primary includes snacks.
Primary does not require a >=120 min gap from the previous meal.
Those two restrictions are prespecified sensitivities.

IMPORTANT:
- Use only the meal-start image as the image-model input.
- Do not use later/end-of-meal photos for prediction.
- Nutrient source-range and energy-consistency flags are QC flags only at this stage.
- Wearable availability is not required for the primary nutrition-vs-PPGR cohort.
"""
    (outdir/"00_STAGE0C_FROZEN_PROTOCOL.txt").write_text(protocol,encoding="utf-8")

    print(json.dumps(summary,indent=2,ensure_ascii=False))
    print("\nWrote:",outdir)

if __name__=="__main__":
    main()
