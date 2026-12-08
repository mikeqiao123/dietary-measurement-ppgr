
from pathlib import Path
import argparse, json, re, math
import numpy as np
import pandas as pd

PART_RE = re.compile(r"CGMacros-(\d+)", re.I)
IMAGE_EXTS = {".jpg",".jpeg",".png",".bmp",".webp",".tif",".tiff"}
NUTRIENTS = ["Calories","Carbs","Protein","Fat","Fiber"]

def norm_pid(x):
    s=str(x).strip()
    m=re.search(r"(\d+)", s)
    return f"CGMacros-{int(m.group(1)):03d}" if m else s

def parse_dt(s):
    return pd.to_datetime(s, errors="coerce")

def numeric(s):
    return pd.to_numeric(s, errors="coerce")

def resolve_image(pdir, value, image_index):
    if pd.isna(value):
        return "", False, "missing"
    v=str(value).strip().strip('"').strip("'")
    if not v:
        return "", False, "missing"
    v2=v.replace("\\", "/")
    p=Path(v2)
    candidates = [p] if p.is_absolute() else [pdir/p, pdir/Path(v2).name, pdir.parent/p]
    for c in candidates:
        if c.exists():
            return str(c.resolve()), True, "exact"
    # fallback: unique basename match within participant
    hits=image_index.get(Path(v2).name.lower(), [])
    if len(hits)==1:
        return str(hits[0].resolve()), True, "basename_unique"
    if len(hits)>1:
        return "", False, "basename_ambiguous"
    return "", False, "not_found"

def window_stats(ts, values, t0, lo_min, hi_min):
    if len(ts)==0 or pd.isna(t0):
        return dict(n=0, first_offset=np.nan, last_offset=np.nan,
                    span_min=np.nan, median_gap_min=np.nan, max_gap_min=np.nan)
    lo=t0 + pd.Timedelta(minutes=lo_min)
    hi=t0 + pd.Timedelta(minutes=hi_min)
    mask=(ts>=lo) & (ts<=hi) & np.isfinite(values)
    idx=np.flatnonzero(mask)
    if len(idx)==0:
        return dict(n=0, first_offset=np.nan, last_offset=np.nan,
                    span_min=np.nan, median_gap_min=np.nan, max_gap_min=np.nan)
    x=ts[idx]
    offs=np.array([(z-t0).total_seconds()/60 for z in x], dtype=float)
    if len(x)>=2:
        gaps=np.diff(x.astype("datetime64[ns]")).astype("timedelta64[s]").astype(float)/60.0
        med=float(np.nanmedian(gaps))
        mx=float(np.nanmax(gaps))
        span=float((x[-1]-x[0]).total_seconds()/60)
    else:
        med=mx=span=np.nan
    return dict(n=int(len(x)), first_offset=float(offs[0]), last_offset=float(offs[-1]),
                span_min=span, median_gap_min=med, max_gap_min=mx)

def nearest_value(ts, values, t0, lo_min, hi_min):
    lo=t0 + pd.Timedelta(minutes=lo_min)
    hi=t0 + pd.Timedelta(minutes=hi_min)
    mask=(ts>=lo) & (ts<=hi) & np.isfinite(values)
    idx=np.flatnonzero(mask)
    if len(idx)==0:
        return np.nan, np.nan
    d=np.array([abs((ts[i]-t0).total_seconds()) for i in idx])
    i=idx[int(np.argmin(d))]
    return float(values[i]), float((ts[i]-t0).total_seconds()/60)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root", default=r"D:\DigitalDiet\Nutrition5k\raw\CGMacros")
    args=ap.parse_args()

    root=Path(args.root)
    if not root.exists():
        raise FileNotFoundError(root)

    pdirs=[]
    for p in root.iterdir():
        if p.is_dir() and PART_RE.fullmatch(p.name):
            pdirs.append(p)
    pdirs=sorted(pdirs, key=lambda p:int(PART_RE.fullmatch(p.name).group(1)))
    if not pdirs:
        raise RuntimeError("No CGMacros-XXX participant folders found.")

    outdir=root/"CGMacros_Stage0B_Audit"
    outdir.mkdir(parents=True, exist_ok=True)

    meal_rows=[]
    part_rows=[]
    unresolved=[]
    schema_rows=[]

    for pdir in pdirs:
        pid=pdir.name
        csvs=list(pdir.glob("*.csv"))
        if len(csvs)!=1:
            raise RuntimeError(f"{pid}: expected 1 CSV, found {len(csvs)}")
        cp=csvs[0]
        df=pd.read_csv(cp, encoding="utf-8-sig", low_memory=False)
        df.columns=[str(c).strip() for c in df.columns]

        if "Timestamp" not in df.columns:
            raise RuntimeError(f"{pid}: Timestamp column missing")

        df["Timestamp_parsed"]=parse_dt(df["Timestamp"])
        bad_ts=int(df["Timestamp_parsed"].isna().sum())
        df=df.sort_values("Timestamp_parsed").reset_index(drop=True)

        # normalize numeric columns if present
        for c in ["Libre GL","Dexcom GL","HR","Calories (Activity)","METs","Steps",
                  "Calories","Carbs","Protein","Fat","Fiber","Amount Consumed"]:
            if c in df.columns:
                df[c]=numeric(df[c])

        # Candidate meal definitions, kept separately for audit.
        meal_type_flag = df["Meal Type"].notna() if "Meal Type" in df.columns else pd.Series(False,index=df.index)
        nutrient_flag = pd.Series(False,index=df.index)
        for c in ["Calories","Carbs","Protein","Fat","Fiber"]:
            if c in df.columns:
                nutrient_flag |= df[c].notna()
        image_flag = df["Image path"].notna() if "Image path" in df.columns else pd.Series(False,index=df.index)
        candidate = meal_type_flag | nutrient_flag | image_flag

        # Participant image index
        image_index={}
        for ip in pdir.rglob("*"):
            if ip.is_file() and ip.suffix.lower() in IMAGE_EXTS:
                image_index.setdefault(ip.name.lower(), []).append(ip)

        ts=df["Timestamp_parsed"].to_numpy(dtype="datetime64[ns]")
        ts_pd=pd.DatetimeIndex(df["Timestamp_parsed"])

        sensor_arrays={}
        for c in ["Dexcom GL","Libre GL","HR","Calories (Activity)","METs","Steps"]:
            if c in df.columns:
                sensor_arrays[c]=df[c].to_numpy(dtype=float)

        cand_idx=np.flatnonzero(candidate.to_numpy())
        duplicate_meal_timestamps = int(df.loc[candidate,"Timestamp_parsed"].duplicated(keep=False).sum())

        # cadence diagnostics
        cadence={}
        for c in ["Dexcom GL","Libre GL","HR","Calories (Activity)","METs","Steps"]:
            if c not in sensor_arrays:
                continue
            m=np.isfinite(sensor_arrays[c]) & df["Timestamp_parsed"].notna().to_numpy()
            t=ts_pd[m]
            if len(t)>=2:
                gaps=np.diff(t.to_numpy(dtype="datetime64[ns]")).astype("timedelta64[s]").astype(float)/60
                cadence[c]={
                    "n_nonmissing":int(m.sum()),
                    "median_gap_min":float(np.nanmedian(gaps)),
                    "p95_gap_min":float(np.nanpercentile(gaps,95))
                }
            else:
                cadence[c]={"n_nonmissing":int(m.sum()),"median_gap_min":None,"p95_gap_min":None}

        for j,i in enumerate(cand_idx, start=1):
            r=df.iloc[i]
            t0=r["Timestamp_parsed"]

            resolved, exists, method=resolve_image(pdir, r.get("Image path", np.nan), image_index)
            if r.get("Image path", np.nan) is not np.nan and pd.notna(r.get("Image path", np.nan)) and not exists:
                unresolved.append({
                    "participant":pid,
                    "row_index":int(i),
                    "timestamp":str(r.get("Timestamp","")),
                    "image_path_raw":str(r.get("Image path","")),
                    "resolution_method":method
                })

            row={
                "participant":pid,
                "meal_event_within_participant":j,
                "source_row_index":int(i),
                "timestamp_raw":r.get("Timestamp",""),
                "timestamp":t0,
                "flag_meal_type":bool(meal_type_flag.iloc[i]),
                "flag_nutrient":bool(nutrient_flag.iloc[i]),
                "flag_image_path":bool(image_flag.iloc[i]),
                "meal_type":r.get("Meal Type", np.nan),
                "image_path_raw":r.get("Image path", np.nan),
                "image_resolved":bool(exists),
                "image_resolution_method":method,
                "image_resolved_path":resolved,
            }

            for c in NUTRIENTS + ["Amount Consumed"]:
                row[c]=r.get(c, np.nan)

            row["core_nutrients_complete"]=bool(
                all(pd.notna(row.get(c,np.nan)) for c in ["Calories","Carbs","Protein","Fat"])
            )

            # CGM windows: audit only; no eligibility rule frozen here.
            for sensor in ["Dexcom GL","Libre GL"]:
                if sensor not in sensor_arrays:
                    for tag in ["pre15","post60","post120","post180"]:
                        for k in ["n","first_offset","last_offset","span_min","median_gap_min","max_gap_min"]:
                            row[f"{sensor}_{tag}_{k}"]=np.nan
                    row[f"{sensor}_baseline_nearest"]=np.nan
                    row[f"{sensor}_baseline_offset_min"]=np.nan
                    continue
                vals=sensor_arrays[sensor]
                for tag,lo,hi in [
                    ("pre15",-15,0),
                    ("post60",0,60),
                    ("post120",0,120),
                    ("post180",0,180)
                ]:
                    st=window_stats(ts_pd,vals,t0,lo,hi)
                    for k,v in st.items():
                        row[f"{sensor}_{tag}_{k}"]=v
                b,boff=nearest_value(ts_pd,vals,t0,-15,0)
                row[f"{sensor}_baseline_nearest"]=b
                row[f"{sensor}_baseline_offset_min"]=boff

            # Wearable windows; audit pre-meal availability only.
            for sensor in ["HR","Calories (Activity)","METs","Steps"]:
                if sensor not in sensor_arrays:
                    for tag in ["pre60","pre120"]:
                        row[f"{sensor}_{tag}_n"]=np.nan
                        row[f"{sensor}_{tag}_span_min"]=np.nan
                    continue
                vals=sensor_arrays[sensor]
                for tag,lo,hi in [("pre60",-60,-1),("pre120",-120,-1)]:
                    st=window_stats(ts_pd,vals,t0,lo,hi)
                    row[f"{sensor}_{tag}_n"]=st["n"]
                    row[f"{sensor}_{tag}_span_min"]=st["span_min"]

            meal_rows.append(row)

        part_rows.append({
            "participant":pid,
            "n_rows":int(len(df)),
            "bad_timestamp_rows":bad_ts,
            "n_candidate_meal_rows":int(candidate.sum()),
            "n_meal_type_rows":int(meal_type_flag.sum()),
            "n_nutrient_rows":int(nutrient_flag.sum()),
            "n_image_path_rows":int(image_flag.sum()),
            "n_duplicate_candidate_timestamp_rows":duplicate_meal_timestamps,
            "n_core_nutrient_complete":int(sum(
                all(pd.notna(df.iloc[i].get(c,np.nan)) for c in ["Calories","Carbs","Protein","Fat"])
                for i in cand_idx
            )),
            "n_resolved_candidate_images":int(sum(
                resolve_image(pdir, df.iloc[i].get("Image path",np.nan), image_index)[1]
                for i in cand_idx
            )),
            "cadence_json":json.dumps(cadence)
        })

        schema_rows.append({
            "participant":pid,
            "columns":" | ".join(df.columns),
            "has_dexcom":"Dexcom GL" in df.columns,
            "has_libre":"Libre GL" in df.columns,
            "has_hr":"HR" in df.columns,
            "has_activity_calories":"Calories (Activity)" in df.columns,
            "has_mets":"METs" in df.columns,
            "has_steps":"Steps" in df.columns,
            "has_meal_type":"Meal Type" in df.columns,
            "has_image_path":"Image path" in df.columns
        })

    meals=pd.DataFrame(meal_rows)
    parts=pd.DataFrame(part_rows)
    pd.DataFrame(schema_rows).to_csv(outdir/"participant_schema_normalized.csv",index=False)
    meals.to_csv(outdir/"meal_candidate_master_audit.csv",index=False)
    parts.to_csv(outdir/"participant_meal_cgm_summary.csv",index=False)
    pd.DataFrame(unresolved).to_csv(outdir/"unresolved_image_references.csv",index=False)

    # Link bio.csv, but do not use it yet for inclusion/exclusion.
    bio_path=root/"bio.csv"
    bio_summary={}
    if bio_path.exists():
        bio=pd.read_csv(bio_path,encoding="utf-8-sig",low_memory=False)
        bio.columns=[str(c).strip() for c in bio.columns]
        if "subject" in bio.columns:
            bio["participant"]=bio["subject"].map(norm_pid)
            known=set(p.name for p in pdirs)
            bio["matches_participant_folder"]=bio["participant"].isin(known)
            bio.to_csv(outdir/"bio_linkage_audit.csv",index=False)
            bio_summary={
                "bio_rows":int(len(bio)),
                "bio_unique_participants":int(bio["participant"].nunique()),
                "bio_rows_matching_folder":int(bio["matches_participant_folder"].sum())
            }

    # Compact aggregate diagnostics.
    def finite_count(col):
        return int(pd.to_numeric(meals[col],errors="coerce").notna().sum()) if col in meals else 0

    meal_type_counts={}
    if "meal_type" in meals:
        meal_type_counts={str(k):int(v) for k,v in meals["meal_type"].fillna("<missing>").value_counts().items()}

    summary={
        "n_participants":int(parts["participant"].nunique()),
        "n_candidate_meal_rows":int(len(meals)),
        "candidate_definition":"Meal Type nonmissing OR any nutrient nonmissing OR Image path nonmissing",
        "n_meal_type_rows":int(meals["flag_meal_type"].sum()),
        "n_nutrient_rows":int(meals["flag_nutrient"].sum()),
        "n_image_path_rows":int(meals["flag_image_path"].sum()),
        "n_core_nutrient_complete":int(meals["core_nutrients_complete"].sum()),
        "n_image_resolved":int(meals["image_resolved"].sum()),
        "n_unresolved_image_refs":int(len(unresolved)),
        "meal_type_counts":meal_type_counts,
        "dexcom_post120_nonzero_points":int((pd.to_numeric(meals["Dexcom GL_post120_n"],errors="coerce").fillna(0)>0).sum()),
        "libre_post120_nonzero_points":int((pd.to_numeric(meals["Libre GL_post120_n"],errors="coerce").fillna(0)>0).sum()),
        "hr_pre60_nonzero_points":int((pd.to_numeric(meals["HR_pre60_n"],errors="coerce").fillna(0)>0).sum()),
        "activity_calories_pre60_nonzero_points":int((pd.to_numeric(meals["Calories (Activity)_pre60_n"],errors="coerce").fillna(0)>0).sum()),
        "mets_pre60_nonzero_points":int((pd.to_numeric(meals["METs_pre60_n"],errors="coerce").fillna(0)>0).sum()),
        "steps_pre60_nonzero_points":int((pd.to_numeric(meals["Steps_pre60_n"],errors="coerce").fillna(0)>0).sum()),
        **bio_summary
    }
    (outdir/"stage0B_summary.json").write_text(
        json.dumps(summary,indent=2,ensure_ascii=False),encoding="utf-8"
    )

    print(json.dumps(summary,indent=2,ensure_ascii=False))
    print("\nWrote:")
    print(outdir)

if __name__=="__main__":
    main()
