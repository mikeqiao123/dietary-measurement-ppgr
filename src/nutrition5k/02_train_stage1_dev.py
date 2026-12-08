from pathlib import Path
import argparse, json, math, random, time
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models

TARGETS=["carb_g","kcal","fat_g","protein_g"]

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def get_device(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        return torch.device("cuda")
    if name == "dml":
        import torch_directml
        return torch_directml.device()
    raise ValueError(name)

class FoodDataset(Dataset):
    def __init__(self, df, transform, mu=None, sd=None):
        self.df=df.reset_index(drop=True)
        self.transform=transform
        self.mu=mu; self.sd=sd
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        r=self.df.iloc[i]
        x=Image.open(r.image_path).convert("RGB")
        x=self.transform(x)
        y=np.array([r[t] for t in TARGETS], dtype=np.float32)
        if self.mu is not None:
            y=(y-self.mu)/self.sd
        return x, torch.tensor(y), r.dish_id

def tfms(train):
    if train:
        return transforms.Compose([
            transforms.Resize(256),
            transforms.RandomResizedCrop(224, scale=(0.85,1.0)),
            transforms.RandomHorizontalFlip(0.5),
            transforms.ColorJitter(brightness=0.10, contrast=0.10, saturation=0.10),
            transforms.ToTensor(),
            transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
        ])
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
    ])

def make_model(name):
    if name=="resnet50":
        m=models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        m.fc=nn.Linear(m.fc.in_features, 4)
        head=m.fc
    elif name=="efficientnet_b0":
        m=models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        m.classifier[1]=nn.Linear(m.classifier[1].in_features,4)
        head=m.classifier
    else:
        raise ValueError(name)
    return m, head

def freeze_all_but_head(model, head):
    for p in model.parameters(): p.requires_grad=False
    for p in head.parameters(): p.requires_grad=True

def unfreeze_all(model):
    for p in model.parameters(): p.requires_grad=True

def metrics(y, p):
    out={}
    for j,t in enumerate(TARGETS):
        yt=y[:,j]; pt=p[:,j]
        rmse=float(np.sqrt(mean_squared_error(yt,pt)))
        mae=float(mean_absolute_error(yt,pt))
        r2=float(r2_score(yt,pt))
        pr=float(pearsonr(yt,pt).statistic) if np.std(yt)>0 and np.std(pt)>0 else np.nan
        # calibration y = intercept + slope * prediction
        slope, intercept = np.polyfit(pt, yt, 1) if np.std(pt)>0 else (np.nan,np.nan)
        out[t]={"MAE":mae,"RMSE":rmse,"R2":r2,"Pearson_r":pr,
                "calibration_slope":float(slope),"calibration_intercept":float(intercept)}
    return out

@torch.no_grad()
def predict(model, loader, device, mu, sd):
    model.eval()
    ys=[]; ps=[]; ids=[]
    for x,y,dish in loader:
        x=x.to(device)
        pred=model(x).detach().cpu().numpy()
        y=y.numpy()
        pred=pred*sd+mu
        y=y*sd+mu
        ys.append(y); ps.append(pred); ids.extend(list(dish))
    return np.vstack(ys), np.vstack(ps), ids

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root", default=r"D:\DigitalDiet\Nutrition5k")
    ap.add_argument("--model", choices=["mean","resnet50","efficientnet_b0"], required=True)
    ap.add_argument("--device", default="auto", choices=["auto","cpu","cuda","dml"])
    ap.add_argument("--seed", type=int, default=20260924)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--workers", type=int, default=0)  # Windows-safe default
    ap.add_argument("--max-epochs", type=int, default=35)
    ap.add_argument("--warmup-epochs", type=int, default=3)
    ap.add_argument("--patience", type=int, default=7)
    args=ap.parse_args()

    seed_all(args.seed)
    root=Path(args.root)
    outdir=root/"Stage1_1"/f"dev_{args.model}"
    outdir.mkdir(parents=True, exist_ok=True)
    df=pd.read_csv(root/"Stage1_1"/"stage1_manifest.csv")
    tr=df[df.analysis_split=="train"].copy()
    va=df[df.analysis_split=="val"].copy()

    mu=tr[TARGETS].mean().values.astype(np.float32)
    sd=tr[TARGETS].std(ddof=0).replace(0,1).values.astype(np.float32)

    if args.model=="mean":
        pred=np.tile(tr[TARGETS].mean().values, (len(va),1))
        y=va[TARGETS].values
        met=metrics(y,pred)
        pd.DataFrame({"dish_id":va.dish_id, **{f"true_{t}":y[:,j] for j,t in enumerate(TARGETS)},
                      **{f"pred_{t}":pred[:,j] for j,t in enumerate(TARGETS)}}).to_csv(outdir/"val_predictions.csv",index=False)
        (outdir/"metrics.json").write_text(json.dumps(met,indent=2),encoding="utf-8")
        print(json.dumps(met,indent=2))
        return

    device=get_device(args.device)
    train_ds=FoodDataset(tr,tfms(True),mu,sd)
    val_ds=FoodDataset(va,tfms(False),mu,sd)
    train_dl=DataLoader(train_ds,batch_size=args.batch_size,shuffle=True,num_workers=args.workers)
    val_dl=DataLoader(val_ds,batch_size=args.batch_size,shuffle=False,num_workers=args.workers)

    model,head=make_model(args.model)
    model=model.to(device)
    freeze_all_but_head(model,head)
    loss_fn=nn.SmoothL1Loss()
    opt=torch.optim.AdamW(filter(lambda p:p.requires_grad, model.parameters()),lr=3e-4,weight_decay=1e-4)

    best=math.inf; best_epoch=-1; bad=0; history=[]
    for epoch in range(1,args.max_epochs+1):
        if epoch==args.warmup_epochs+1:
            unfreeze_all(model)
            opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-4)

        model.train(); losses=[]
        for x,y,_ in train_dl:
            x=x.to(device); y=y.to(device)
            opt.zero_grad(set_to_none=True)
            pred=model(x)
            loss=loss_fn(pred,y)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().cpu()))

        yv,pv,ids=predict(model,val_dl,device,mu,sd)
        met=metrics(yv,pv)
        carb_rmse=met["carb_g"]["RMSE"]
        history.append({"epoch":epoch,"train_loss":float(np.mean(losses)),
                        "val_carb_rmse":carb_rmse})
        print(f"epoch={epoch:02d} train_loss={np.mean(losses):.4f} val_carb_RMSE={carb_rmse:.4f}")

        if carb_rmse < best - 1e-6:
            best=carb_rmse; best_epoch=epoch; bad=0
            torch.save(model.state_dict(), outdir/"best_model.pt")
            pd.DataFrame({"dish_id":ids, **{f"true_{t}":yv[:,j] for j,t in enumerate(TARGETS)},
                          **{f"pred_{t}":pv[:,j] for j,t in enumerate(TARGETS)}}).to_csv(outdir/"best_val_predictions.csv",index=False)
            (outdir/"best_metrics.json").write_text(json.dumps(met,indent=2),encoding="utf-8")
        else:
            bad += 1
            if bad >= args.patience:
                break

    pd.DataFrame(history).to_csv(outdir/"training_history.csv",index=False)
    summary={"model":args.model,"seed":args.seed,"device":str(device),
             "best_epoch":best_epoch,"best_val_carb_rmse":best,
             "target_mean":mu.tolist(),"target_sd":sd.tolist()}
    (outdir/"run_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps(summary,indent=2))

if __name__=="__main__":
    main()
