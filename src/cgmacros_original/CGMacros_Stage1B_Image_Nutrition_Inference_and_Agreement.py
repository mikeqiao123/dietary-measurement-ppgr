
from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd
from PIL import Image

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import pearsonr, spearmanr

# Frozen Nutrition5k output order
N5K_TARGETS = ["carb_g","kcal","fat_g","protein_g"]

# Mapping to CGMacros logged columns
MAP = {
    "carb_g":"Carbs",
    "kcal":"Calories",
    "fat_g":"Fat",
    "protein_g":"Protein"
}

class ImgDS(Dataset):
    def __init__(self, df, tfm):
        self.df=df.reset_index(drop=True)
        self.tfm=tfm
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        r=self.df.iloc[i]
        p=Path(r["image_resolved_path"])
        if not p.exists():
            raise FileNotFoundError(p)
        x=self.tfm(Image.open(p).convert("RGB"))
        return x, int(r["row_index"])

def test_transform():
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
    ])

def make_model():
    m=models.resnet50(weights=None)
    m.fc=nn.Linear(m.fc.in_features,4)
    return m

def agreement(y,p):
    y=np.asarray(y,float); p=np.asarray(p,float)
    slope,intercept=np.polyfit(p,y,1) if np.std(p)>0 else (np.nan,np.nan)
    diff=p-y
    return {
        "n":int(len(y)),
        "MAE_discrepancy":float(mean_absolute_error(y,p)),
        "RMSE_discrepancy":float(np.sqrt(mean_squared_error(y,p))),
        "mean_bias_image_minus_logged":float(np.mean(diff)),
        "median_bias_image_minus_logged":float(np.median(diff)),
        "R2_vs_logged":float(r2_score(y,p)),
        "Pearson_r":float(pearsonr(y,p).statistic) if np.std(y)>0 and np.std(p)>0 else np.nan,
        "Spearman_rho":float(spearmanr(y,p).statistic) if np.std(y)>0 and np.std(p)>0 else np.nan,
        "calibration_slope_logged_on_image":float(slope),
        "calibration_intercept_logged_on_image":float(intercept),
    }

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--nutrition5k-root",default=r"D:\DigitalDiet\Nutrition5k")
    ap.add_argument("--cgmacros-root",default=r"D:\DigitalDiet\Nutrition5k\raw\CGMacros")
    ap.add_argument("--device",default="cpu",choices=["cpu","cuda","auto","dml"])
    ap.add_argument("--batch-size",type=int,default=16)
    ap.add_argument("--workers",type=int,default=0)
    args=ap.parse_args()

    n5k=Path(args.nutrition5k_root)
    cg=Path(args.cgmacros_root)

    manifest_path=n5k/"Stage1_1"/"stage1_manifest.csv"
    model_path=n5k/"Stage1_1"/"FINAL_TEST"/"final_model.pt"
    cg_path=cg/"CGMacros_Stage0D_Frozen"/"primary_modeling_master.csv"

    for p in [manifest_path,model_path,cg_path]:
        if not p.exists():
            raise FileNotFoundError(p)

    # Reconstruct the exact target scaler used in final Nutrition5k refit:
    # all 2755 official training dishes only.
    man=pd.read_csv(manifest_path)
    tr=man[man["official_split"]=="train"].copy()
    if len(tr)!=2755:
        raise RuntimeError(f"Expected 2755 Nutrition5k official-train dishes, found {len(tr)}")
    mu=tr[N5K_TARGETS].mean().to_numpy(np.float32)
    sd=tr[N5K_TARGETS].std(ddof=0).replace(0,1).to_numpy(np.float32)

    d=pd.read_csv(cg_path,low_memory=False)
    if len(d)!=1378:
        raise RuntimeError(f"Expected 1378 frozen CGMacros meals, found {len(d)}")
    if d["image_resolved_path"].nunique()!=1378:
        raise RuntimeError("Expected one unique meal-start image per meal.")

    if args.device=="auto":
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif args.device=="cpu":
        device=torch.device("cpu")
    elif args.device=="cuda":
        device=torch.device("cuda")
    elif args.device=="dml":
        import torch_directml
        device=torch_directml.device()

    model=make_model()
    try:
        state=torch.load(model_path,map_location="cpu",weights_only=True)
    except TypeError:
        state=torch.load(model_path,map_location="cpu")
    model.load_state_dict(state)
    model=model.to(device)
    model.eval()

    # Stable row id used for downstream merge
    d=d.reset_index(drop=True).copy()
    d["row_index"]=np.arange(len(d),dtype=int)

    ds=ImgDS(d,test_transform())
    dl=DataLoader(ds,batch_size=args.batch_size,shuffle=False,num_workers=args.workers)

    preds=[]
    row_ids=[]
    with torch.no_grad():
        for x,idx in dl:
            z=model(x.to(device)).detach().cpu().numpy()
            raw=z*sd+mu
            preds.append(raw)
            row_ids.extend(idx.numpy().tolist())

    P=np.vstack(preds)
    pred_df=pd.DataFrame({
        "row_index":row_ids,
        "image_pred_Carbs":P[:,0],
        "image_pred_Calories":P[:,1],
        "image_pred_Fat":P[:,2],
        "image_pred_Protein":P[:,3],
    })

    out=d.merge(pred_df,on="row_index",how="left",validate="one_to_one")

    # IMPORTANT: logged nutrition is a comparator/reference, not laboratory ground truth.
    summary={}
    for n5k_t,cg_col in MAP.items():
        pred_col=f"image_pred_{cg_col}"
        summary[cg_col]=agreement(
            pd.to_numeric(out[cg_col],errors="coerce"),
            pd.to_numeric(out[pred_col],errors="coerce")
        )

    # Simple range diagnostics only; do not clip predictions.
    pred_range={}
    for col in ["Carbs","Calories","Fat","Protein"]:
        s=pd.to_numeric(out[f"image_pred_{col}"],errors="coerce")
        pred_range[col]={
            "min":float(s.min()),
            "p01":float(s.quantile(.01)),
            "median":float(s.median()),
            "p99":float(s.quantile(.99)),
            "max":float(s.max()),
            "n_negative":int((s<0).sum())
        }

    outdir=cg/"CGMacros_Stage1B_ImageNutrition"
    outdir.mkdir(parents=True,exist_ok=True)

    out.to_csv(outdir/"image_nutrition_predictions_1378.csv",index=False)

    key={
        "n_meals":int(len(out)),
        "n_participants":int(out["participant"].nunique()),
        "nutrition5k_model":"Frozen Stage1.1 ResNet50, 9-epoch refit on 2755 official train dishes",
        "cgmacros_mode":"zero-shot external-domain inference; no CGMacros image fine-tuning",
        "preprocessing":"Frozen Nutrition5k test preprocessing: Resize(256) + CenterCrop(224) + ImageNet normalization",
        "comparison_note":"CGMacros logged nutrition is not laboratory ground truth; reported quantities are agreement/discrepancy, not absolute image-estimation error.",
        "agreement_vs_logged":summary,
        "image_prediction_ranges":pred_range
    }
    (outdir/"stage1B_image_nutrition_summary.json").write_text(
        json.dumps(key,indent=2,ensure_ascii=False),encoding="utf-8"
    )

    print(json.dumps(key,indent=2,ensure_ascii=False))
    print("\nWrote:",outdir)

if __name__=="__main__":
    main()
