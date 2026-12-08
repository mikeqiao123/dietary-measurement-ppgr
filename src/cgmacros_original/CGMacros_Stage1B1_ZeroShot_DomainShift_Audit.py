
from pathlib import Path
import argparse, json, math
import numpy as np
import pandas as pd
from PIL import Image, ImageOps, ImageDraw, ImageFont

NUTRIENTS=["Carbs","Calories","Fat","Protein"]

def safe_text(s, maxlen=80):
    s=str(s)
    return s if len(s)<=maxlen else s[:maxlen-3]+"..."

def add_discrepancies(d):
    for n in NUTRIENTS:
        d[f"{n}_diff_image_minus_logged"]=pd.to_numeric(d[f"image_pred_{n}"],errors="coerce")-pd.to_numeric(d[n],errors="coerce")
        d[f"{n}_absdiff"]=d[f"{n}_diff_image_minus_logged"].abs()
    return d

def make_sheet(rows, outpath, title, thumb_w=320, thumb_h=240, cols=3):
    rows=rows.copy().reset_index(drop=True)
    cell_w=360
    cell_h=360
    margin=20
    header_h=60
    n=len(rows)
    nrows=math.ceil(n/cols)
    canvas=Image.new("RGB",(cols*cell_w+2*margin,nrows*cell_h+header_h+2*margin),"white")
    draw=ImageDraw.Draw(canvas)
    draw.text((margin,15),title,fill="black")
    for i,r in rows.iterrows():
        rr=i//cols; cc=i%cols
        x0=margin+cc*cell_w; y0=header_h+margin+rr*cell_h
        p=Path(r["image_resolved_path"])
        try:
            im=Image.open(p).convert("RGB")
            im.thumbnail((thumb_w,thumb_h))
            x=x0+(thumb_w-im.width)//2
            y=y0
            canvas.paste(im,(x,y))
        except Exception:
            draw.rectangle([x0,y0,x0+thumb_w,y0+thumb_h],outline="black")
            draw.text((x0+10,y0+10),"IMAGE READ ERROR",fill="black")
        txt=(
            f'{r["participant"]} | {safe_text(r["meal_type_norm"],20)}\n'
            f'Logged C/K/F/P: {r["Carbs"]:.1f} / {r["Calories"]:.0f} / {r["Fat"]:.1f} / {r["Protein"]:.1f}\n'
            f'Image  C/K/F/P: {r["image_pred_Carbs"]:.1f} / {r["image_pred_Calories"]:.0f} / '
            f'{r["image_pred_Fat"]:.1f} / {r["image_pred_Protein"]:.1f}'
        )
        draw.multiline_text((x0,y0+thumb_h+10),txt,fill="black",spacing=4)
    canvas.save(outpath,quality=92)

def corr_summary(g):
    out={}
    for n in NUTRIENTS:
        y=pd.to_numeric(g[n],errors="coerce")
        p=pd.to_numeric(g[f"image_pred_{n}"],errors="coerce")
        out[n]={
            "n":int(len(g)),
            "logged_mean":float(y.mean()),
            "image_mean":float(p.mean()),
            "mean_diff_image_minus_logged":float((p-y).mean()),
            "pearson":float(y.corr(p,method="pearson")),
            "spearman":float(y.corr(p,method="spearman")),
        }
    return out

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",default=r"D:\DigitalDiet\Nutrition5k\raw\CGMacros")
    ap.add_argument("--seed",type=int,default=20260927)
    args=ap.parse_args()

    root=Path(args.root)
    src=root/"CGMacros_Stage1B_ImageNutrition"/"image_nutrition_predictions_1378.csv"
    if not src.exists():
        raise FileNotFoundError(src)

    d=pd.read_csv(src,low_memory=False)
    d=add_discrepancies(d)

    outdir=root/"CGMacros_Stage1B1_DomainShift_Audit"
    outdir.mkdir(parents=True,exist_ok=True)

    # Random audit sample, stratified roughly by meal type.
    rng=np.random.default_rng(args.seed)
    random_parts=[]
    for mt,g in d.groupby("meal_type_norm"):
        take=min(12,len(g))
        random_parts.append(g.sample(n=take,random_state=args.seed))
    random_sample=pd.concat(random_parts,ignore_index=True).drop_duplicates("row_index")
    if len(random_sample)>48:
        random_sample=random_sample.sample(n=48,random_state=args.seed)
    random_sample.to_csv(outdir/"random_visual_audit_sample.csv",index=False)

    # Largest carbohydrate discrepancies
    top_carb=d.nlargest(36,"Carbs_absdiff").copy()
    top_carb.to_csv(outdir/"top36_carb_discrepancies.csv",index=False)

    # Lowest and highest predicted carb to see OOD behavior
    extremes=pd.concat([
        d.nsmallest(18,"image_pred_Carbs"),
        d.nlargest(18,"image_pred_Carbs")
    ]).drop_duplicates("row_index")
    extremes.to_csv(outdir/"carb_prediction_extremes.csv",index=False)

    make_sheet(random_sample,outdir/"CONTACT_SHEET_random48.jpg",
               "Random meal-start audit: logged vs image-derived nutrition",cols=3)
    make_sheet(top_carb,outdir/"CONTACT_SHEET_top36_carb_discrepancy.jpg",
               "Largest carbohydrate discrepancies",cols=3)
    make_sheet(extremes,outdir/"CONTACT_SHEET_carb_prediction_extremes.jpg",
               "Lowest/highest image-predicted carbohydrate",cols=3)

    # By meal type
    by_mt={}
    rows=[]
    for mt,g in d.groupby("meal_type_norm"):
        s=corr_summary(g)
        by_mt[str(mt)]=s
        for n,v in s.items():
            rows.append({"meal_type":mt,"nutrient":n,**v})
    pd.DataFrame(rows).to_csv(outdir/"agreement_by_meal_type.csv",index=False)

    # Image geometry
    geom=[]
    for _,r in d.iterrows():
        p=Path(r["image_resolved_path"])
        try:
            with Image.open(p) as im:
                w,h=im.size
            geom.append({
                "row_index":r["row_index"],
                "participant":r["participant"],
                "width":w,"height":h,
                "orientation":"landscape" if w>h else ("portrait" if h>w else "square"),
                "aspect_ratio":w/h
            })
        except Exception:
            geom.append({
                "row_index":r["row_index"],"participant":r["participant"],
                "width":np.nan,"height":np.nan,"orientation":"unreadable","aspect_ratio":np.nan
            })
    geom=pd.DataFrame(geom)
    geom.to_csv(outdir/"image_geometry_1378.csv",index=False)

    summary={
        "n_meals":int(len(d)),
        "meal_type_counts":{str(k):int(v) for k,v in d["meal_type_norm"].value_counts().items()},
        "orientation_counts":{str(k):int(v) for k,v in geom["orientation"].value_counts().items()},
        "aspect_ratio_median":float(geom["aspect_ratio"].median()),
        "overall_agreement":corr_summary(d),
        "interpretation_guardrail":"This audit checks alignment and domain-shift patterns. Do not use it to choose a new primary preprocessing pipeline based on CGMacros labels."
    }
    (outdir/"stage1B1_domain_shift_audit_summary.json").write_text(
        json.dumps(summary,indent=2,ensure_ascii=False),encoding="utf-8"
    )

    print(json.dumps({
        "n_meals":summary["n_meals"],
        "orientation_counts":summary["orientation_counts"],
        "aspect_ratio_median":summary["aspect_ratio_median"],
        "carb_by_meal_type":{
            k:{"pearson":v["Carbs"]["pearson"],"spearman":v["Carbs"]["spearman"]}
            for k,v in by_mt.items()
        }
    },indent=2,ensure_ascii=False))
    print("\nWrote:",outdir)

if __name__=="__main__":
    main()
