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
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def get_device(name):
    if name=="auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name=="cpu":
        return torch.device("cpu")
    if name=="cuda":
        return torch.device("cuda")
    if name=="dml":
        import torch_directml
        return torch_directml.device()
    raise ValueError(name)

class DS(Dataset):
    def __init__(self,df,tfm,mu,sd):
        self.df=df.reset_index(drop=True)
        self.tfm=tfm
        self.mu=mu
        self.sd=sd
    def __len__(self):
        return len(self.df)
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
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([.485,.456,.406],[.229,.224,.225])
    ])

def make_model():
    m=models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    m.fc=nn.Linear(m.fc.in_features,4)
    return m,m.fc

def metrics(y,p):
    out={}
    for j,t in enumerate(TARGETS):
        yt=y[:,j]
        pt=p[:,j]
        out[t]={
            "MAE":float(mean_absolute_error(yt,pt)),
            "RMSE":float(np.sqrt(mean_squared_error(yt,pt))),
            "R2":float(r2_score(yt,pt)),
            "Pearson_r":float(pearsonr(yt,pt).statistic) if np.std(pt)>0 and np.std(yt)>0 else np.nan
        }
    return out

@torch.no_grad()
def predict(model,dl,device,mu,sd):
    model.eval()
    ys=[];ps=[];ids=[]
    for x,y,d in dl:
        pp=model(x.to(device)).detach().cpu().numpy()*sd+mu
        yy=y.numpy()*sd+mu
        ys.append(yy);ps.append(pp);ids.extend(list(d))
    return np.vstack(ys),np.vstack(ps),ids

def run_seed(df,root,seed,device,batch_size,workers,epochs=9,warmup=3):
    seed_all(seed)
    tr=df[df.official_split=="train"].copy()
    te=df[df.official_split=="test"].copy()

    mu=tr[TARGETS].mean().values.astype(np.float32)
    sd=tr[TARGETS].std(ddof=0).replace(0,1).values.astype(np.float32)

    trdl=DataLoader(DS(tr,tform(True),mu,sd),batch_size=batch_size,shuffle=True,num_workers=workers)
    tedl=DataLoader(DS(te,tform(False),mu,sd),batch_size=batch_size,shuffle=False,num_workers=workers)

    model,head=make_model()
    model=model.to(device)

    for p in model.parameters():
        p.requires_grad=False
    for p in head.parameters():
        p.requires_grad=True

    opt=torch.optim.AdamW(
        filter(lambda p:p.requires_grad,model.parameters()),
        lr=3e-4,weight_decay=1e-4
    )
    loss_fn=nn.SmoothL1Loss()

    for epoch in range(1,epochs+1):
        if epoch==warmup+1:
            for p in model.parameters():
                p.requires_grad=True
            opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-4)

        model.train()
        losses=[]
        for x,y,_ in trdl:
            x=x.to(device);y=y.to(device)
            opt.zero_grad(set_to_none=True)
            loss=loss_fn(model(x),y)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().cpu()))
        print(f"seed={seed} epoch={epoch:02d}/{epochs} loss={np.mean(losses):.4f}")

    y,p,ids=predict(model,tedl,device,mu,sd)
    met=metrics(y,p)

    outdir=root/"Stage1_2"/"B_SEED_STABILITY"/f"seed_{seed}"
    outdir.mkdir(parents=True,exist_ok=True)
    pd.DataFrame({
        "dish_id":ids,
        **{f"true_{t}":y[:,j] for j,t in enumerate(TARGETS)},
        **{f"pred_{t}":p[:,j] for j,t in enumerate(TARGETS)}
    }).to_csv(outdir/"test_predictions.csv",index=False)
    (outdir/"test_metrics.json").write_text(json.dumps(met,indent=2),encoding="utf-8")
    torch.save(model.state_dict(),outdir/"model.pt")
    return met

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",default=r"D:\DigitalDiet\Nutrition5k")
    ap.add_argument("--device",default="cpu",choices=["auto","cpu","cuda","dml"])
    ap.add_argument("--batch-size",type=int,default=16)
    ap.add_argument("--workers",type=int,default=0)
    ap.add_argument("--seeds",nargs="+",type=int,default=[42,3407])
    args=ap.parse_args()

    root=Path(args.root)
    df=pd.read_csv(root/"Stage1_1"/"stage1_manifest.csv")
    device=get_device(args.device)

    rows=[]
    orig=json.loads((root/"Stage1_1"/"FINAL_TEST"/"test_metrics.json").read_text(encoding="utf-8"))
    rows.append({
        "seed":20260924,
        **{f"{t}_{m}":orig[t][m] for t in TARGETS for m in ["MAE","RMSE","R2","Pearson_r"]}
    })

    for seed in args.seeds:
        met=run_seed(df,root,seed,device,args.batch_size,args.workers)
        rows.append({
            "seed":seed,
            **{f"{t}_{m}":met[t][m] for t in TARGETS for m in ["MAE","RMSE","R2","Pearson_r"]}
        })

    outdir=root/"Stage1_2"/"B_SEED_STABILITY"
    sdf=pd.DataFrame(rows)
    sdf.to_csv(outdir/"seed_level_metrics.csv",index=False)

    stats=[]
    for col in [c for c in sdf.columns if c!="seed"]:
        x=sdf[col].astype(float)
        stats.append({
            "metric":col,
            "mean":float(x.mean()),
            "sd":float(x.std(ddof=1)),
            "min":float(x.min()),
            "max":float(x.max())
        })
    pd.DataFrame(stats).to_csv(outdir/"seed_stability_summary.csv",index=False)

    print("\nThree-seed carbohydrate RMSE:")
    print(sdf[["seed","carb_g_RMSE"]].to_string(index=False))
    print("\nMean ± SD:",
          float(sdf["carb_g_RMSE"].mean()),
          "±",
          float(sdf["carb_g_RMSE"].std(ddof=1)))

if __name__=="__main__":
    main()
