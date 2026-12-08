
from pathlib import Path
import argparse, json, re
import pandas as pd
from PIL import Image

IMAGE_EXTS={".jpg",".jpeg",".png",".bmp",".webp",".tif",".tiff"}

def safe_read_csv(path):
    for enc in ["utf-8-sig","utf-8","latin1"]:
        try:
            return pd.read_csv(path, encoding=enc, low_memory=False), enc, ""
        except Exception:
            pass
    return None, "", "unreadable"

def guess_role(cols, filename):
    s=" ".join([filename.lower()]+[str(c).lower() for c in cols])
    roles=[]
    if any(k in s for k in ["dexcom","libre","glucose","cgm"]): roles.append("CGM/glucose")
    if any(k in s for k in ["meal","carb","protein","fat","calorie","nutrition"]): roles.append("meal/nutrition")
    if any(k in s for k in ["fitbit","steps","heart","hr","activity","sleep"]): roles.append("wearable/activity")
    if any(k in s for k in ["bio","hba1c","bmi","age","sex","gender","fasting"]): roles.append("participant/bio")
    if any(k in s for k in ["image","photo","picture","img"]): roles.append("image-reference")
    return "; ".join(sorted(set(roles))) if roles else "other/unknown"

def looks_like_path_column(series, colname):
    name=str(colname).lower()
    if any(k in name for k in ["image","photo","picture","img","path","file"]):
        return True
    vals=series.dropna().astype(str).head(100)
    if len(vals)==0:
        return False
    pat=re.compile(r"\.(jpg|jpeg|png|bmp|webp|tif|tiff)$", re.I)
    return vals.str.contains(pat, regex=True).mean() > 0.2

def resolve_ref(csv_path, root, value):
    v=str(value).strip().strip('"').strip("'")
    if not v or v.lower()=="nan":
        return None
    p=Path(v)
    candidates=[p] if p.is_absolute() else [csv_path.parent/p, root/p]
    for c in candidates:
        if c.exists():
            return c.resolve()
    return None

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root", default=r"D:\DigitalDiet\Nutrition5k\raw\CGMacros\CGMacros-001")
    args=ap.parse_args()

    root=Path(args.root)
    if not root.exists():
        raise FileNotFoundError(f"Root folder not found: {root}")

    outdir=root.parent/"CGMacros_Stage0_Audit"
    outdir.mkdir(parents=True, exist_ok=True)

    files=[p for p in root.rglob("*") if p.is_file()]
    file_rows=[]
    ext_counts={}
    for p in files:
        ext=p.suffix.lower()
        ext_counts[ext]=ext_counts.get(ext,0)+1
        rp=p.relative_to(root)
        file_rows.append({
            "relative_path":str(rp),
            "extension":ext,
            "size_bytes":p.stat().st_size,
            "top_level_folder":rp.parts[0] if len(rp.parts)>1 else ""
        })
    pd.DataFrame(file_rows).to_csv(outdir/"file_inventory.csv",index=False)

    csv_rows=[]
    ref_rows=[]
    participant_values=set()

    csv_files=[p for p in files if p.suffix.lower()==".csv"]
    for p in csv_files:
        df,enc,err=safe_read_csv(p)
        if df is None:
            csv_rows.append({
                "relative_path":str(p.relative_to(root)),
                "read_ok":False,"encoding":"","n_rows":"","n_cols":"",
                "columns":"","guessed_role":"unreadable","error":err
            })
            continue
        cols=list(df.columns)
        csv_rows.append({
            "relative_path":str(p.relative_to(root)),
            "read_ok":True,"encoding":enc,"n_rows":len(df),"n_cols":len(cols),
            "columns":" | ".join(map(str,cols)),
            "guessed_role":guess_role(cols,p.name),"error":""
        })

        for c in cols:
            cl=str(c).lower()
            if cl in ["subject","subject_id","participant","participant_id","patient","patient_id","id"]:
                for v in df[c].dropna().astype(str).unique()[:10000]:
                    participant_values.add(v)

        for c in cols:
            try:
                if looks_like_path_column(df[c], c):
                    for v in df[c].dropna().astype(str).unique()[:20000]:
                        resolved=resolve_ref(p,root,v)
                        ref_rows.append({
                            "csv_relative_path":str(p.relative_to(root)),
                            "column":str(c),"value":v,
                            "resolved_exists":resolved is not None,
                            "resolved_path":str(resolved) if resolved else ""
                        })
            except Exception:
                pass

    pd.DataFrame(csv_rows).to_csv(outdir/"csv_schema_inventory.csv",index=False)
    pd.DataFrame(ref_rows).to_csv(outdir/"possible_file_references.csv",index=False)

    image_files=[p for p in files if p.suffix.lower() in IMAGE_EXTS]
    img_rows=[]
    unreadable=0
    dim_counts={}
    for p in image_files:
        try:
            with Image.open(p) as im:
                w,h=im.size
                mode=im.mode
            dim=f"{w}x{h}"
            dim_counts[dim]=dim_counts.get(dim,0)+1
            img_rows.append({
                "relative_path":str(p.relative_to(root)),
                "read_ok":True,"width":w,"height":h,"mode":mode,
                "size_bytes":p.stat().st_size
            })
        except Exception as e:
            unreadable += 1
            img_rows.append({
                "relative_path":str(p.relative_to(root)),
                "read_ok":False,"width":"","height":"","mode":"",
                "size_bytes":p.stat().st_size,"error":str(e)
            })
    pd.DataFrame(img_rows).to_csv(outdir/"image_inventory.csv",index=False)

    summary={
        "root":str(root),
        "total_files":len(files),
        "extension_counts":dict(sorted(ext_counts.items())),
        "n_csv_files":len(csv_files),
        "n_image_files":len(image_files),
        "n_unreadable_images":unreadable,
        "image_dimension_counts":dict(sorted(dim_counts.items(), key=lambda x:-x[1])[:20]),
        "top_level_directories":sorted([p.name for p in root.iterdir() if p.is_dir()]),
        "top_level_files":sorted([p.name for p in root.iterdir() if p.is_file()]),
        "n_unique_candidate_participant_ids_from_csv":len(participant_values),
        "candidate_participant_ids_sample":sorted(list(participant_values))[:100],
        "n_possible_file_references":len(ref_rows),
        "n_resolved_file_references":sum(1 for r in ref_rows if r["resolved_exists"])
    }
    (outdir/"stage0A_summary.json").write_text(
        json.dumps(summary,indent=2,ensure_ascii=False),encoding="utf-8"
    )

    print(json.dumps(summary,indent=2,ensure_ascii=False))
    print("\nWrote audit outputs to:")
    print(outdir)

if __name__=="__main__":
    main()
