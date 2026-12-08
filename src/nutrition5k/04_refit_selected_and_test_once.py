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
    if name=="auto": return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name=="cpu": return torch.device("cpu")
    if name=="cuda": return torch.device("cuda")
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
        return transforms.Compose([transforms.Resize(256),
            transforms.RandomResizedCrop(224,scale=(.85,1.0)),
            transforms.RandomHorizontalFlip(.5),
            transforms.ColorJitter(brightness=.10,contrast=.10,saturation=.10),
            transforms.ToTensor(),
            transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    return transforms.Compose([transforms.Resize(256),transforms.CenterCrop(224),
        transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])

def make_model(name):
    if name=="resnet50":
        m=models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        m.fc=nn.Linear(m.fc.in_features,4); head=m.fc
    elif name=="efficientnet_b0":
        m=models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        m.classifier[1]=nn.Linear(m.classifier[1].in_features,4); head=m.classifier
    else: raise ValueError(name)
    return m,head

def metrics(y,p):
    out={}
    for j,t in enumerate(TARGETS):
        yt=y[:,j]; pt=p[:,j]
        slope,intercept=np.polyfit(pt,yt,1) if np.std(pt)>0 else (np.nan,np.nan)
        out[t]={"MAE":float(mean_absolute_error(yt,pt)),
                "RMSE":float(np.sqrt(mean_squared_error(yt,pt))),
                "R2":float(r2_score(yt,pt)),
                "Pearson_r":float(pearsonr(yt,pt).statistic) if np.std(pt)>0 else np.nan,
                "calibration_slope":float(slope),"calibration_intercept":float(intercept)}
    return out

@torch.no_grad()
def pred(model,dl,device,mu,sd):
    model.eval(); ys=[];ps=[];ids=[]
    for x,y,d in dl:
        pp=model(x.to(device)).cpu().numpy()*sd+mu
        yy=y.numpy()*sd+mu
        ys.append(yy);ps.append(pp);ids.extend(list(d))
    return np.vstack(ys),np.vstack(ps),ids

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",default=r"D:\DigitalDiet\Nutrition5k")
    ap.add_argument("--device",default="auto",choices=["auto","cpu","cuda","dml"])
    ap.add_argument("--seed",type=int,default=20260924)
    ap.add_argument("--batch-size",type=int,default=16)
    ap.add_argument("--workers",type=int,default=0)
    ap.add_argument("--warmup-epochs",type=int,default=3)
    args=ap.parse_args()

    seed_all(args.seed)
    root=Path(args.root)
    sel=json.loads((root/"Stage1_1"/"MODEL_SELECTION_FROZEN.json").read_text())
    name=sel["selected_model"]; epochs=int(sel["selected_epoch"])
    df=pd.read_csv(root/"Stage1_1"/"stage1_manifest.csv")
    tr=df[df.official_split=="train"].copy()
    te=df[df.official_split=="test"].copy()

    mu=tr[TARGETS].mean().values.astype(np.float32)
    sd=tr[TARGETS].std(ddof=0).replace(0,1).values.astype(np.float32)
    device=get_device(args.device)

    train_dl=DataLoader(DS(tr,tform(True),mu,sd),batch_size=args.batch_size,shuffle=True,num_workers=args.workers)
    test_dl=DataLoader(DS(te,tform(False),mu,sd),batch_size=args.batch_size,shuffle=False,num_workers=args.workers)

    model,head=make_model(name); model=model.to(device)
    for p in model.parameters(): p.requires_grad=False
    for p in head.parameters(): p.requires_grad=True
    opt=torch.optim.AdamW(filter(lambda p:p.requires_grad,model.parameters()),lr=3e-4,weight_decay=1e-4)
    loss_fn=nn.SmoothL1Loss()

    for epoch in range(1,epochs+1):
        if epoch==args.warmup_epochs+1:
            for p in model.parameters(): p.requires_grad=True
            opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-4)
        model.train(); ls=[]
        for x,y,_ in train_dl:
            x=x.to(device);y=y.to(device)
            opt.zero_grad(set_to_none=True)
            loss=loss_fn(model(x),y);loss.backward();opt.step()
            ls.append(float(loss.detach().cpu()))
        print(f"refit epoch={epoch:02d}/{epochs} loss={np.mean(ls):.4f}")

    y,p,ids=pred(model,test_dl,device,mu,sd)
    met=metrics(y,p)
    outdir=root/"Stage1_1"/"FINAL_TEST"
    outdir.mkdir(exist_ok=True)
    torch.save(model.state_dict(),outdir/"final_model.pt")
    pd.DataFrame({"dish_id":ids,**{f"true_{t}":y[:,j] for j,t in enumerate(TARGETS)},
                  **{f"pred_{t}":p[:,j] for j,t in enumerate(TARGETS)}}).to_csv(outdir/"test_predictions.csv",index=False)
    (outdir/"test_metrics.json").write_text(json.dumps(met,indent=2),encoding="utf-8")
    (outdir/"final_run.json").write_text(json.dumps({"model":name,"epochs":epochs,"seed":args.seed,"device":str(device)},indent=2),encoding="utf-8")
    print(json.dumps(met,indent=2))

if __name__=="__main__":
    main()
