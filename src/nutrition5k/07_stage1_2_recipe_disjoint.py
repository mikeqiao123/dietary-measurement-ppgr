from pathlib import Path
import argparse, json, random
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
    if name=="cpu": return torch.device("cpu")
    if name=="cuda": return torch.device("cuda")
    if name=="auto": return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name=="dml":
        import torch_directml
        return torch_directml.device()
    raise ValueError(name)

class DS(Dataset):
    def __init__(self,df,tfm,mu,sd):
        self.df=df.reset_index(drop=True); self.tfm=tfm; self.mu=mu; self.sd=sd
    def __len__(self): return len(self.df)
    def __getitem__(self,i):
        r=self.df.iloc[i]
        x=self.tfm(Image.open(r.image_path).convert("RGB"))
        y=np.array([r[t] for t in TARGETS],dtype=np.float32)
        return x,torch.tensor((y-self.mu)/self.sd),r.dish_id

def tform(train):
    if train:
        return transforms.Compose([
            transforms.Resize(256),
            transforms.RandomResizedCrop(224,scale=(.85,1.0)),
            transforms.RandomHorizontalFlip(.5),
            transforms.ColorJitter(brightness=.10,contrast=.10,saturation=.10),
            transforms.ToTensor(),
            transforms.Normalize([.485,.456,.406],[.229,.224,.225])
        ])
    return transforms.Compose([
        transforms.Resize(256),transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([.485,.456,.406],[.229,.224,.225])
    ])

def metrics(y,p):
    out={}
    for j,t in enumerate(TARGETS):
        yt=y[:,j]; pt=p[:,j]
        out[t]={
            "MAE":float(mean_absolute_error(yt,pt)),
            "RMSE":float(np.sqrt(mean_squared_error(yt,pt))),
            "R2":float(r2_score(yt,pt)),
            "Pearson_r":float(pearsonr(yt,pt).statistic) if np.std(pt)>0 and np.std(yt)>0 else np.nan
        }
    return out

@torch.no_grad()
def predict(model,dl,device,mu,sd):
    model.eval(); ys=[]; ps=[]; ids=[]
    for x,y,d in dl:
        pp=model(x.to(device)).cpu().numpy()*sd+mu
        yy=y.numpy()*sd+mu
        ys.append(yy); ps.append(pp); ids.extend(list(d))
    return np.vstack(ys),np.vstack(ps),ids

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",default=r"D:\DigitalDiet\Nutrition5k")
    ap.add_argument("--device",default="cpu",choices=["cpu","cuda","auto","dml"])
    ap.add_argument("--batch-size",type=int,default=16)
    ap.add_argument("--workers",type=int,default=0)
    ap.add_argument("--seed",type=int,default=20260924)
    args=ap.parse_args()

    seed_all(args.seed)
    root=Path(args.root)
    df=pd.read_csv(root/"Stage1_1"/"stage1_manifest.csv")
    train=df[df.official_split=="train"].copy()
    test=df[df.official_split=="test"].copy()

    test_groups=set(test.recipe_group.astype(str))
    train["overlaps_test_recipe"]=train.recipe_group.astype(str).isin(test_groups)
    removed=train[train.overlaps_test_recipe].copy()
    strict=train[~train.overlaps_test_recipe].copy()
    remaining=set(strict.recipe_group.astype(str)) & test_groups
    if remaining:
        raise RuntimeError("Exact recipe overlap remains after filtering.")

    print(f"Official train: {len(train)}")
    print(f"Removed overlapping-recipe train dishes: {len(removed)}")
    print(f"Strict train: {len(strict)}")
    print(f"Official test: {len(test)}")
    print(f"Remaining exact-recipe overlap groups: {len(remaining)}")

    mu=strict[TARGETS].mean().values.astype(np.float32)
    sd=strict[TARGETS].std(ddof=0).replace(0,1).values.astype(np.float32)
    device=get_device(args.device)

    trdl=DataLoader(DS(strict,tform(True),mu,sd),batch_size=args.batch_size,shuffle=True,num_workers=args.workers)
    tedl=DataLoader(DS(test,tform(False),mu,sd),batch_size=args.batch_size,shuffle=False,num_workers=args.workers)

    model=models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    model.fc=nn.Linear(model.fc.in_features,4)
    head=model.fc
    model=model.to(device)

    for p in model.parameters(): p.requires_grad=False
    for p in head.parameters(): p.requires_grad=True
    opt=torch.optim.AdamW(filter(lambda p:p.requires_grad,model.parameters()),lr=3e-4,weight_decay=1e-4)
    loss_fn=nn.SmoothL1Loss()

    for epoch in range(1,10):
        if epoch==4:
            for p in model.parameters(): p.requires_grad=True
            opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-4)
        model.train(); ls=[]
        for x,y,_ in trdl:
            x=x.to(device); y=y.to(device)
            opt.zero_grad(set_to_none=True)
            loss=loss_fn(model(x),y); loss.backward(); opt.step()
            ls.append(float(loss.detach().cpu()))
        print(f"strict epoch={epoch:02d}/9 loss={np.mean(ls):.4f}")

    y,p,ids=predict(model,tedl,device,mu,sd)
    met=metrics(y,p)
    primary=json.loads((root/"Stage1_1"/"FINAL_TEST"/"test_metrics.json").read_text(encoding="utf-8"))

    outdir=root/"Stage1_2"/"C_RECIPE_DISJOINT"
    outdir.mkdir(parents=True,exist_ok=True)
    pd.DataFrame({
        "dish_id":ids,
        **{f"true_{t}":y[:,j] for j,t in enumerate(TARGETS)},
        **{f"pred_{t}":p[:,j] for j,t in enumerate(TARGETS)}
    }).to_csv(outdir/"test_predictions.csv",index=False)
    removed[["dish_id","recipe_group"]].to_csv(outdir/"removed_train_dishes.csv",index=False)
    (outdir/"test_metrics.json").write_text(json.dumps(met,indent=2),encoding="utf-8")

    summary={
        "official_train_n":int(len(train)),
        "removed_train_n":int(len(removed)),
        "strict_train_n":int(len(strict)),
        "official_test_n":int(len(test)),
        "remaining_recipe_overlap_groups":0,
        "primary_carb_RMSE":float(primary["carb_g"]["RMSE"]),
        "strict_carb_RMSE":float(met["carb_g"]["RMSE"]),
        "delta_RMSE_strict_minus_primary":float(met["carb_g"]["RMSE"]-primary["carb_g"]["RMSE"])
    }
    (outdir/"recipe_disjoint_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    torch.save(model.state_dict(),outdir/"strict_model.pt")
    print(json.dumps(summary,indent=2))

if __name__=="__main__":
    main()
