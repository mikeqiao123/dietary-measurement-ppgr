from __future__ import annotations

from pathlib import Path
import argparse, hashlib, json, platform, subprocess, sys
import importlib.metadata as im
import numpy as np
import pandas as pd

try:
    from PIL import Image, ImageOps, ImageDraw
except Exception:
    Image = ImageOps = ImageDraw = None

NUTRIENTS_DFOOD = [
    "Carbohydrate (g)", "Fat (g)", "Protein (g)", "Fiber (g)", "Calorie (kcal)"
]

def norm_id(x, width=6):
    if pd.isna(x):
        return None
    s = str(x).strip()
    if s.endswith(".0"):
        s = s[:-2]
    return s.zfill(width)

def boolish(s):
    if pd.api.types.is_bool_dtype(s):
        return s.fillna(False)
    return s.astype(str).str.strip().str.lower().isin(["true","1","yes","y"])

def sha256_file(p: Path, chunk=1024*1024):
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            b=f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

def rmse(y,p):
    y=np.asarray(y,float); p=np.asarray(p,float)
    return float(np.sqrt(np.mean((y-p)**2)))

def find_existing(*paths):
    for p in paths:
        if p and Path(p).exists():
            return Path(p)
    return None

def audit_dfood_truth(droot: Path, out: Path):
    raw_path=droot/"truth"/"truth_raw.xlsx"
    xls_path=droot/"truth"/"truth.xls"
    if not raw_path.exists():
        raw_path=droot/"truth_raw.xlsx"
    if not xls_path.exists():
        xls_path=droot/"truth.xls"

    result={"status":"SKIP","reason":None}
    if not raw_path.exists() or not xls_path.exists():
        result["reason"]=f"Missing raw/xls: {raw_path} | {xls_path}"
        return result

    raw=pd.read_excel(raw_path)
    official=pd.read_excel(xls_path)

    id_raw="Image ID" if "Image ID" in raw.columns else "图片编号"
    id_off="Image ID" if "Image ID" in official.columns else "图片编号"

    block=raw[id_raw].notna().astype(int).cumsum()
    raw["_image_id"]=raw.groupby(block)[id_raw].transform(
        lambda s: s.dropna().iloc[0] if s.notna().any() else np.nan
    ).map(norm_id)

    aliases={
        "Carbohydrate (g)":["Carbohydrate (g)","碳水化合物质量(g)"],
        "Fat (g)":["Fat (g)","脂肪质量(g)"],
        "Protein (g)":["Protein (g)","蛋白质质量(g)"],
        "Fiber (g)":["Fiber (g)","纤维素质量(g)"],
        "Calorie (kcal)":["Calorie (kcal)","热量(kcal)"],
    }
    selected={}
    for dst,cands in aliases.items():
        for c in cands:
            if c in raw.columns:
                selected[dst]=c
                break
        if dst not in selected:
            raise RuntimeError(f"DFood raw missing nutrient column for {dst}")

    for dst,src in selected.items():
        raw[dst]=pd.to_numeric(raw[src],errors="coerce")

    agg=raw.groupby("_image_id",as_index=False)[NUTRIENTS_DFOOD].sum(min_count=1)
    official=official.copy()
    official["_image_id"]=official[id_off].map(norm_id)

    off_alias={}
    for dst,cands in aliases.items():
        for c in cands:
            if c in official.columns:
                off_alias[dst]=c
                break
        if dst not in off_alias:
            raise RuntimeError(f"DFood truth.xls missing nutrient column for {dst}")
        official[dst]=pd.to_numeric(official[off_alias[dst]],errors="coerce")

    z=agg.merge(
        official[["_image_id"]+NUTRIENTS_DFOOD],
        on="_image_id", how="outer", suffixes=("_aggregated_raw","_official"),
        indicator=True, validate="one_to_one"
    )

    summary={
        "status":"PASS",
        "n_aggregated_raw":int(len(agg)),
        "n_official_truth_xls":int(len(official)),
        "n_merged_both":int((z["_merge"]=="both").sum()),
        "n_raw_only":int((z["_merge"]=="left_only").sum()),
        "n_official_only":int((z["_merge"]=="right_only").sum()),
        "nutrients":{}
    }
    any_bad=False
    for n in NUTRIENTS_DFOOD:
        a=z[f"{n}_aggregated_raw"]
        b=z[f"{n}_official"]
        dif=(a-b).abs()
        summary["nutrients"][n]={
            "max_abs_diff":float(dif.max(skipna=True)),
            "n_abs_diff_gt_1e-6":int((dif>1e-6).sum()),
            "n_abs_diff_gt_1e-4":int((dif>1e-4).sum()),
            "n_abs_diff_gt_0.01":int((dif>0.01).sum()),
        }
        if (dif>0.01).any():
            any_bad=True
        z[f"{n}_abs_diff"]=dif

    if summary["n_raw_only"] or summary["n_official_only"] or any_bad:
        summary["status"]="FAIL_OR_REVIEW"

    z.to_csv(out/"dfood_truth_reconciliation_all.csv",index=False,encoding="utf-8-sig")
    diffcols=["_image_id","_merge"]+[c for c in z.columns if c.endswith("_abs_diff")]
    badmask=(z["_merge"]!="both")
    for c in [x for x in z.columns if x.endswith("_abs_diff")]:
        badmask |= z[c].fillna(np.inf)>0.01
    z.loc[badmask].to_csv(out/"dfood_truth_reconciliation_mismatches.csv",index=False,encoding="utf-8-sig")
    return summary

def add_hash_rows(rows, dataset, split, ids, paths, participants=None):
    participants = participants if participants is not None else [""]*len(paths)
    missing=0
    for eid,pv,pid in zip(ids,paths,participants):
        p=Path(str(pv))
        if not p.exists():
            missing += 1
            rows.append({
                "dataset":dataset,"split":split,"entity_id":str(eid),
                "participant":str(pid),"path":str(p),"exists":False,"sha256":""
            })
            continue
        rows.append({
            "dataset":dataset,"split":split,"entity_id":str(eid),
            "participant":str(pid),"path":str(p),"exists":True,
            "sha256":sha256_file(p)
        })
    return missing

def audit_hashes(nroot: Path, cgroot: Path, droot: Path, out: Path):
    rows=[]
    notes=[]

    nman=nroot/"Stage1_1"/"stage1_manifest.csv"
    if nman.exists():
        n=pd.read_csv(nman,low_memory=False)
        for split in ["train","test"]:
            z=n[n["official_split"]==split]
            add_hash_rows(rows,"Nutrition5k",split,z["dish_id"],z["image_path"])
    else:
        notes.append(f"Missing Nutrition5k manifest: {nman}")

    cgp=find_existing(
        cgroot/"CGMacros_Stage0D_Frozen"/"primary_modeling_master.csv",
        cgroot/"CGMacros_Stage0C_Frozen"/"primary_analysis_master.csv"
    )
    if cgp:
        c=pd.read_csv(cgp,low_memory=False)
        add_hash_rows(
            rows,"CGMacros","primary",range(len(c)),c["image_resolved_path"],
            c["participant"].astype(str)
        )
    else:
        notes.append("Missing CGMacros primary master")

    dp=droot/"DFoodTJ_Stage0C_Frozen_ExternalValidation"/"PRIMARY_unique_hash_external_validation_manifest.csv"
    if dp.exists():
        q=pd.read_csv(dp,low_memory=False)
        if "sha256" in q.columns and q["sha256"].notna().all():
            for _,r in q.iterrows():
                rows.append({
                    "dataset":"DFoodTJ","split":"primary_unique_hash",
                    "entity_id":str(r["image_id"]),
                    "participant":str(r.get("patient_id","")),
                    "path":str(r["image_path"]),
                    "exists":Path(str(r["image_path"])).exists(),
                    "sha256":str(r["sha256"])
                })
        else:
            add_hash_rows(
                rows,"DFoodTJ","primary_unique_hash",q["image_id"],q["image_path"],
                q.get("patient_id",pd.Series([""]*len(q)))
            )
    else:
        notes.append(f"Missing DFood primary manifest: {dp}")

    inv=pd.DataFrame(rows)
    if len(inv)==0:
        return {"status":"SKIP","notes":notes}

    inv.to_csv(out/"image_hash_inventory.csv",index=False,encoding="utf-8-sig")
    good=inv[inv["exists"] & inv["sha256"].ne("")].copy()

    summary={"status":"PASS","notes":notes,"n_hashed":int(len(good)),
             "n_missing_files":int((~inv["exists"]).sum()),"within":{},"cross":{}}

    # Within-dataset duplicate hashes
    for ds,g in good.groupby("dataset"):
        vc=g["sha256"].value_counts()
        dup=set(vc[vc>1].index)
        dz=g[g["sha256"].isin(dup)].copy()
        cross_part=0
        if "participant" in dz.columns and len(dz):
            cross_part=sum(
                1 for _,h in dz.groupby("sha256")
                if h["participant"].replace("",np.nan).nunique(dropna=True)>1
            )
        summary["within"][ds]={
            "n_records":int(len(g)),
            "n_unique_hashes":int(g["sha256"].nunique()),
            "n_duplicate_hash_groups":int(len(dup)),
            "n_records_in_duplicate_groups":int(len(dz)),
            "duplicate_groups_cross_participant":int(cross_part)
        }

    # Cross-dataset overlaps
    dsets=sorted(good["dataset"].unique())
    cross_rows=[]
    for i,a in enumerate(dsets):
        for b in dsets[i+1:]:
            ga=good[good.dataset==a]
            gb=good[good.dataset==b]
            ov=set(ga.sha256)&set(gb.sha256)
            summary["cross"][f"{a}__{b}"]={"n_shared_exact_hashes":int(len(ov))}
            for h in sorted(ov):
                for _,ra in ga[ga.sha256==h].iterrows():
                    for _,rb in gb[gb.sha256==h].iterrows():
                        cross_rows.append({
                            "dataset_a":a,"entity_a":ra["entity_id"],"path_a":ra["path"],
                            "dataset_b":b,"entity_b":rb["entity_id"],"path_b":rb["path"],
                            "sha256":h
                        })
    pd.DataFrame(cross_rows).to_csv(
        out/"cross_dataset_exact_hash_overlaps.csv",index=False,encoding="utf-8-sig"
    )

    # Specific Nutrition5k train-test image overlap
    if {"Nutrition5k"}.issubset(set(good.dataset)):
        tr=set(good[(good.dataset=="Nutrition5k")&(good.split=="train")].sha256)
        te=set(good[(good.dataset=="Nutrition5k")&(good.split=="test")].sha256)
        summary["nutrition5k_train_test_exact_image_overlap"]=int(len(tr&te))

    if any(v["n_shared_exact_hashes"]>0 for v in summary["cross"].values()):
        summary["status"]="FAIL_OR_REVIEW"
    if summary["within"].get("CGMacros",{}).get("n_duplicate_hash_groups",0)>0:
        summary["status"]="FAIL_OR_REVIEW"
    return summary

def audit_cg_photo_timing(cgroot: Path, fallback_repo: Path|None, out: Path):
    cand=find_existing(
        cgroot/"CGMacros_Stage0B_Audit"/"meal_candidate_master_audit.csv",
        fallback_repo/"data/cgmacros/meal_candidate_master_audit.csv" if fallback_repo else None
    )
    prim=find_existing(
        cgroot/"CGMacros_Stage0C_Frozen"/"primary_analysis_master.csv",
        fallback_repo/"data/cgmacros/primary_analysis_master.csv" if fallback_repo else None
    )
    if not cand or not prim:
        return {"status":"SKIP","reason":"Candidate audit or primary master missing"}

    c=pd.read_csv(cand,low_memory=False)
    p=pd.read_csv(prim,low_memory=False)
    c["timestamp"]=pd.to_datetime(c["timestamp"],errors="coerce")
    p["timestamp"]=pd.to_datetime(p["timestamp"],errors="coerce")
    c["_fi"]=boolish(c["flag_image_path"])
    c["_fn"]=boolish(c["flag_nutrient"])

    pair_rows=[]
    n_after=0
    first_after=[]
    n_prior=0
    for _,r in p.iterrows():
        z=c[(c["participant"]==r["participant"]) & c["_fi"] & (~c["_fn"])].copy()
        z["offset_min"]=(z["timestamp"]-r["timestamp"]).dt.total_seconds()/60.0
        aft=z[(z["offset_min"]>0)&(z["offset_min"]<=120)].sort_values("offset_min")
        bef=z[(z["offset_min"]<0)&(z["offset_min"]>=-60)].sort_values("offset_min")
        if len(aft):
            n_after += 1
            first_after.append(float(aft.iloc[0]["offset_min"]))
            q=aft.iloc[0]
            pair_rows.append({
                "participant":r["participant"],
                "meal_timestamp":r["timestamp"],
                "candidate_start_image":r["image_resolved_path"],
                "first_later_image":q["image_resolved_path"],
                "later_offset_min":q["offset_min"]
            })
        if len(bef):
            n_prior += 1

    pairs=pd.DataFrame(pair_rows)
    pairs.to_csv(out/"cgmacros_candidate_start_vs_first_later_photo_pairs.csv",index=False,encoding="utf-8-sig")

    summary={
        "status":"REVIEW",
        "n_primary_meals":int(len(p)),
        "primary_rows_with_nutrient_and_image":int(
            (boolish(p["flag_nutrient"]) & boolish(p["flag_image_path"])).sum()
        ),
        "n_primary_with_later_image_only_within_120":int(n_after),
        "first_later_image_offset_median":float(np.median(first_after)) if first_after else None,
        "first_later_image_offset_p25":float(np.quantile(first_after,.25)) if first_after else None,
        "first_later_image_offset_p75":float(np.quantile(first_after,.75)) if first_after else None,
        "n_primary_with_prior_image_only_within_60":int(n_prior),
        "interpretation":"Pattern is consistent with meal-start image followed by after/additional image, but manual/documentation verification is still required."
    }

    # Optional contact sheet of first 20 candidate pairs
    if Image is not None and len(pairs):
        sample=pairs.head(20)
        W,H=360,260
        canvas=Image.new("RGB",(W*2,(H+40)*len(sample)),"white")
        draw=ImageDraw.Draw(canvas)
        made=0
        for rowi,(_,r) in enumerate(sample.iterrows()):
            ok=True
            for coli,col in enumerate(["candidate_start_image","first_later_image"]):
                fp=Path(str(r[col]))
                if not fp.exists():
                    ok=False
                    continue
                try:
                    im=Image.open(fp).convert("RGB")
                    im=ImageOps.contain(im,(W,H))
                    x=coli*W+(W-im.width)//2
                    y=rowi*(H+40)+(H-im.height)//2
                    canvas.paste(im,(x,y))
                except Exception:
                    ok=False
            draw.text((5,rowi*(H+40)+H+3),
                      f"{r['participant']}  start", fill="black")
            draw.text((W+5,rowi*(H+40)+H+3),
                      f"later +{float(r['later_offset_min']):.0f} min", fill="black")
            made += int(ok)
        if made:
            canvas.save(out/"CGMacros_photo_timing_contact_sheet_first20.jpg",quality=92)
            summary["contact_sheet"]="CGMacros_photo_timing_contact_sheet_first20.jpg"

    return summary

def audit_cg_endpoint_and_folds(cgroot: Path, fallback_repo: Path|None, out: Path):
    prim=find_existing(
        cgroot/"CGMacros_Stage0C_Frozen"/"primary_analysis_master.csv",
        fallback_repo/"data/cgmacros/primary_analysis_master.csv" if fallback_repo else None
    )
    result={"status":"PASS"}
    if prim:
        p=pd.read_csv(prim,low_memory=False)
        gap=pd.to_numeric(p["next_meal_gap_min"],errors="coerce")
        exact=p[np.isclose(gap,120,atol=1e-10,equal_nan=False)].copy()
        result["n_primary_next_meal_exactly_120min"]=int(len(exact))
        exact.to_csv(out/"cgmacros_exact_120min_boundary_meals.csv",index=False,encoding="utf-8-sig")
    else:
        result["primary_master"]="missing"

    folds=cgroot/"CGMacros_Stage1A_Logged_Benchmark"/"FROZEN_OUTER_FOLD_ASSIGNMENT.csv"
    if folds.exists():
        f=pd.read_csv(folds,low_memory=False)
        per=f.groupby("participant")["outer_fold"].nunique()
        result["fold_assignment_rows"]=int(len(f))
        result["fold_assignment_participants"]=int(f["participant"].nunique())
        result["participants_spanning_multiple_outer_folds"]=int((per>1).sum())
        result["duplicate_participant_timestamp"]=int(f[["participant","timestamp"]].duplicated().sum())
        result["fold_counts"]={str(k):int(v) for k,v in f["outer_fold"].value_counts().sort_index().items()}
        if (per>1).any() or f[["participant","timestamp"]].duplicated().any():
            result["status"]="FAIL_OR_REVIEW"
    else:
        result["fold_assignment"]="missing"

    paired=cgroot/"CGMacros_Stage1C_Logged_vs_Image_PPGR"/"paired_OOF_predictions_1378.csv"
    if paired.exists():
        w=pd.read_csv(paired,low_memory=False)
        result["stage1C_paired_rows"]=int(len(w))
        result["stage1C_missing_core_predictions"]=int(
            w[["observed_PPGR","rf_context_plus_logged","rf_context_plus_image"]].isna().any(axis=1).sum()
        )
        # Boundary diagnostic without refitting
        if prim and result.get("n_primary_next_meal_exactly_120min",0)>0:
            p=pd.read_csv(prim,low_memory=False)
            p["timestamp"]=pd.to_datetime(p["timestamp"],errors="coerce").astype(str)
            w["timestamp"]=pd.to_datetime(w["timestamp"],errors="coerce").astype(str)
            gap=pd.to_numeric(p["next_meal_gap_min"],errors="coerce")
            boundary=p.loc[np.isclose(gap,120,atol=1e-10,equal_nan=False),["participant","timestamp"]]
            z=w.merge(boundary.assign(_boundary=True),on=["participant","timestamp"],how="left")
            # Force a real boolean dtype before logical negation.
            # If `_boundary` stays object dtype, Python's `~False` / `~True`
            # becomes -1 / -2 and pandas interprets that as column labels.
            z["_boundary"]=z["_boundary"].fillna(False).astype(bool)
            all_delta=rmse(z["observed_PPGR"],z["rf_context_plus_image"])-rmse(z["observed_PPGR"],z["rf_context_plus_logged"])
            zz=z.loc[~z["_boundary"]].copy()
            clean_delta=rmse(zz["observed_PPGR"],zz["rf_context_plus_image"])-rmse(zz["observed_PPGR"],zz["rf_context_plus_logged"])
            result["delta_RMSE_all"]=all_delta
            result["delta_RMSE_excluding_exact120_boundary"]=clean_delta
            result["boundary_delta_change"]=clean_delta-all_delta
    else:
        result["stage1C_paired_predictions"]="missing"

    return result

def audit_environment(out: Path):
    pkgs=["numpy","pandas","scipy","scikit-learn","Pillow","torch","torchvision","openpyxl","xlrd"]
    v={}
    for p in pkgs:
        try:
            v[p]=im.version(p)
        except Exception:
            v[p]=None
    env={
        "python":sys.version,
        "platform":platform.platform(),
        "executable":sys.executable,
        "packages":v
    }
    (out/"environment_snapshot.json").write_text(json.dumps(env,indent=2),encoding="utf-8")
    try:
        cp=subprocess.run([sys.executable,"-m","pip","freeze"],capture_output=True,text=True,check=False)
        (out/"pip_freeze.txt").write_text(cp.stdout,encoding="utf-8")
    except Exception as e:
        (out/"pip_freeze_error.txt").write_text(repr(e),encoding="utf-8")
    return env

def audit_repo(repo: Path|None):
    if not repo or not repo.exists():
        return {"status":"SKIP","reason":"repo path not provided/found"}
    result={"status":"PASS"}
    try:
        head=subprocess.run(["git","-C",str(repo),"rev-parse","HEAD"],capture_output=True,text=True).stdout.strip()
        status=subprocess.run(["git","-C",str(repo),"status","--porcelain"],capture_output=True,text=True).stdout.strip()
        result["git_head"]=head
        result["git_dirty"]=bool(status)
        result["git_status"]=status
    except Exception as e:
        result["git_error"]=repr(e)
    verifier=repo/"tools"/"verify_repo_integrity.py"
    if verifier.exists():
        cp=subprocess.run([sys.executable,str(verifier)],cwd=repo,capture_output=True,text=True)
        result["integrity_returncode"]=cp.returncode
        result["integrity_stdout"]=cp.stdout.strip()
        result["integrity_stderr"]=cp.stderr.strip()
        if cp.returncode!=0:
            result["status"]="FAIL_OR_REVIEW"
    return result

def main():
    ap=argparse.ArgumentParser(description="DigitalDiet audit closure checks")
    ap.add_argument("--nutrition5k-root",default=r"D:\DigitalDiet\Nutrition5k")
    ap.add_argument("--cgmacros-root",default=r"D:\DigitalDiet\Nutrition5k\raw\CGMacros")
    ap.add_argument("--dfood-root",default=r"D:\DigitalDiet\Nutrition5k\raw\DFoodTJ-F-Nutr")
    ap.add_argument("--freeze-repo",default="")
    ap.add_argument("--outdir",default=r"D:\DigitalDiet\AUDIT_20260928")
    args=ap.parse_args()

    nroot=Path(args.nutrition5k_root)
    cgroot=Path(args.cgmacros_root)
    droot=Path(args.dfood_root)
    repo=Path(args.freeze_repo) if args.freeze_repo else None
    out=Path(args.outdir)
    out.mkdir(parents=True,exist_ok=True)

    results={}
    print("[1/6] DFood truth_raw vs truth.xls reconciliation...")
    results["dfood_truth_reconciliation"]=audit_dfood_truth(droot,out)

    print("[2/6] Exact image hash audit across datasets...")
    results["exact_image_hash_audit"]=audit_hashes(nroot,cgroot,droot,out)

    print("[3/6] CGMacros photo timing audit...")
    results["cgmacros_photo_timing"]=audit_cg_photo_timing(cgroot,repo,out)

    print("[4/6] CGMacros endpoint/fold audit...")
    results["cgmacros_endpoint_and_folds"]=audit_cg_endpoint_and_folds(cgroot,repo,out)

    print("[5/6] Environment snapshot...")
    results["environment"]=audit_environment(out)

    print("[6/6] Frozen repository integrity...")
    results["freeze_repo"]=audit_repo(repo)

    (out/"AUDIT_LOCAL_RESULTS.json").write_text(
        json.dumps(results,indent=2,ensure_ascii=False),encoding="utf-8"
    )

    print("\n================ AUDIT SUMMARY ================")
    for k,v in results.items():
        if isinstance(v,dict):
            print(f"{k}: {v.get('status','INFO')}")
    print("Wrote:",out)
    print("Please send AUDIT_LOCAL_RESULTS.json back for final interpretation.")

if __name__=="__main__":
    main()
