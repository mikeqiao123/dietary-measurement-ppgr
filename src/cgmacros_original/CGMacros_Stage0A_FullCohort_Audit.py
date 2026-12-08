
from pathlib import Path
import argparse, json, re
import pandas as pd
from PIL import Image

IMAGE_EXTS={".jpg",".jpeg",".png",".bmp",".webp",".tif",".tiff"}
PARTICIPANT_RE=re.compile(r"^CGMacros-(\d+)$", re.I)

def safe_read_csv(path):
    for enc in ["utf-8-sig","utf-8","latin1"]:
        try:
            return pd.read_csv(path,encoding=enc,low_memory=False),enc,""
        except Exception:
            pass
    return None,"","unreadable"

def guess_role(cols, name):
    s=" ".join([name.lower()]+[str(c).lower() for c in cols])
    roles=[]
    if any(k in s for k in ["dexcom","libre","glucose","cgm"]): roles.append("CGM/glucose")
    if any(k in s for k in ["meal","carb","protein","fat","calorie","nutrition"]): roles.append("meal/nutrition")
    if any(k in s for k in ["fitbit","steps","heart","hr","activity","sleep"]): roles.append("wearable/activity")
    if any(k in s for k in ["bio","hba1c","bmi","age","sex","gender","fasting"]): roles.append("participant/bio")
    if any(k in s for k in ["image","photo","picture","img"]): roles.append("image-reference")
    return "; ".join(sorted(set(roles))) if roles else "other/unknown"

def looks_like_path_column(series, colname):
    n=str(colname).lower()
    if any(k in n for k in ["image","photo","picture","img","path","file"]):
        return True
    vals=series.dropna().astype(str).head(200)
    if len(vals)==0:
        return False
    pat=r"\.(jpg|jpeg|png|bmp|webp|tif|tiff)$"
    return vals.str.contains(pat,case=False,regex=True).mean()>0.2

def resolve_ref(csv_path, participant_dir, dataset_root, value):
    v=str(value).strip().strip('"').strip("'")
    if not v or v.lower()=="nan":
        return None
    p=Path(v)
    candidates=[p] if p.is_absolute() else [
        csv_path.parent/p,
        participant_dir/p,
        dataset_root/p
    ]
    for c in candidates:
        if c.exists():
            return c.resolve()
    return None

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",default=r"D:\DigitalDiet\Nutrition5k\raw\CGMacros")
    args=ap.parse_args()

    root=Path(args.root)
    if not root.exists():
        raise FileNotFoundError(root)

    participant_dirs=[]
    for p in root.iterdir():
        if p.is_dir() and PARTICIPANT_RE.match(p.name):
            participant_dirs.append(p)
    participant_dirs=sorted(participant_dirs,key=lambda p:int(PARTICIPANT_RE.match(p.name).group(1)))

    if not participant_dirs:
        raise RuntimeError("No CGMacros-XXX participant directories found under root.")

    outdir=root/"CGMacros_FullCohort_Stage0_Audit"
    outdir.mkdir(parents=True,exist_ok=True)

    participant_rows=[]
    csv_schema=[]
    file_refs=[]
    img_rows=[]

    for pdir in participant_dirs:
        pid=pdir.name
        files=[p for p in pdir.rglob("*") if p.is_file()]
        csvs=[p for p in files if p.suffix.lower()==".csv"]
        imgs=[p for p in files if p.suffix.lower() in IMAGE_EXTS]

        unreadable=0
        dim_counts={}
        for ip in imgs:
            try:
                with Image.open(ip) as im:
                    w,h=im.size
                dim=f"{w}x{h}"
                dim_counts[dim]=dim_counts.get(dim,0)+1
                img_rows.append({
                    "participant":pid,
                    "relative_path":str(ip.relative_to(root)),
                    "read_ok":True,
                    "width":w,"height":h,
                    "size_bytes":ip.stat().st_size
                })
            except Exception as e:
                unreadable+=1
                img_rows.append({
                    "participant":pid,
                    "relative_path":str(ip.relative_to(root)),
                    "read_ok":False,
                    "width":"","height":"",
                    "size_bytes":ip.stat().st_size,
                    "error":str(e)
                })

        n_refs=0
        n_resolved=0

        for cp in csvs:
            df,enc,err=safe_read_csv(cp)
            if df is None:
                csv_schema.append({
                    "participant":pid,
                    "relative_path":str(cp.relative_to(root)),
                    "read_ok":False,"encoding":"",
                    "n_rows":"","n_cols":"","columns":"",
                    "guessed_role":"unreadable","error":err
                })
                continue

            cols=list(df.columns)
            csv_schema.append({
                "participant":pid,
                "relative_path":str(cp.relative_to(root)),
                "read_ok":True,"encoding":enc,
                "n_rows":len(df),"n_cols":len(cols),
                "columns":" | ".join(map(str,cols)),
                "guessed_role":guess_role(cols,cp.name),
                "error":""
            })

            for c in cols:
                try:
                    if looks_like_path_column(df[c],c):
                        vals=df[c].dropna().astype(str).unique()
                        for v in vals:
                            r=resolve_ref(cp,pdir,root,v)
                            n_refs+=1
                            if r is not None:
                                n_resolved+=1
                            file_refs.append({
                                "participant":pid,
                                "csv_relative_path":str(cp.relative_to(root)),
                                "column":str(c),
                                "value":v,
                                "resolved_exists":r is not None,
                                "resolved_path":str(r) if r else ""
                            })
                except Exception:
                    pass

        participant_rows.append({
            "participant":pid,
            "n_files":len(files),
            "n_csv":len(csvs),
            "n_images":len(imgs),
            "n_unreadable_images":unreadable,
            "n_possible_file_refs":n_refs,
            "n_resolved_file_refs":n_resolved,
            "image_dimensions":"; ".join(f"{k}:{v}" for k,v in sorted(dim_counts.items(), key=lambda x:-x[1])[:10])
        })

    # Top-level files that are not inside participant dirs (e.g. bio.csv)
    top_files=[p for p in root.iterdir() if p.is_file()]
    top_csv=[]
    for cp in top_files:
        if cp.suffix.lower()==".csv":
            df,enc,err=safe_read_csv(cp)
            top_csv.append({
                "relative_path":cp.name,
                "read_ok":df is not None,
                "encoding":enc,
                "n_rows":len(df) if df is not None else "",
                "n_cols":len(df.columns) if df is not None else "",
                "columns":" | ".join(map(str,df.columns)) if df is not None else "",
                "guessed_role":guess_role(df.columns,cp.name) if df is not None else "unreadable",
                "error":err
            })

    pdf=pd.DataFrame(participant_rows)
    pdf.to_csv(outdir/"participant_inventory.csv",index=False)
    pd.DataFrame(csv_schema).to_csv(outdir/"participant_csv_schema_inventory.csv",index=False)
    pd.DataFrame(file_refs).to_csv(outdir/"possible_file_references.csv",index=False)
    pd.DataFrame(img_rows).to_csv(outdir/"image_inventory.csv",index=False)
    pd.DataFrame(top_csv).to_csv(outdir/"top_level_csv_schema.csv",index=False)

    summary={
        "dataset_root":str(root),
        "n_participant_directories":int(len(participant_dirs)),
        "participant_ids":[p.name for p in participant_dirs],
        "total_participant_csv_files":int(pdf["n_csv"].sum()),
        "total_images":int(pdf["n_images"].sum()),
        "total_unreadable_images":int(pdf["n_unreadable_images"].sum()),
        "total_possible_file_refs":int(pdf["n_possible_file_refs"].sum()),
        "total_resolved_file_refs":int(pdf["n_resolved_file_refs"].sum()),
        "participants_with_zero_csv":pdf.loc[pdf.n_csv==0,"participant"].tolist(),
        "participants_with_zero_images":pdf.loc[pdf.n_images==0,"participant"].tolist(),
        "participants_with_unreadable_images":pdf.loc[pdf.n_unreadable_images>0,"participant"].tolist(),
        "top_level_csv_files":[x["relative_path"] for x in top_csv]
    }
    (outdir/"stage0A_fullcohort_summary.json").write_text(
        json.dumps(summary,indent=2,ensure_ascii=False),encoding="utf-8"
    )

    print(json.dumps(summary,indent=2,ensure_ascii=False))
    print("\nWrote:")
    print(outdir)

if __name__=="__main__":
    main()
