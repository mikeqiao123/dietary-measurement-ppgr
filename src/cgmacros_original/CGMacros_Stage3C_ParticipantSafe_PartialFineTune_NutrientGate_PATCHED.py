
from pathlib import Path
import argparse, json, random
import numpy as np
import pandas as pd
from PIL import Image

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models

from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import pearsonr, spearmanr

# Frozen Nutrition5k model output order
SRC_TARGETS = ["carb_g","kcal","fat_g","protein_g"]

# Same quantities in CGMacros, in source-model output order
CG_TARGETS = ["Carbs","Calories","Fat","Protein"]

# Stage3B probe column corresponding to each CG target
PROBE_COLS = {
    "Carbs":"probe_Carbs",
    "Calories":"probe_Calories",
    "Fat":"probe_Fat",
    "Protein":"probe_Protein",
}

def set_seed(seed):
    # Python's random.seed does not accept numpy integer scalars (e.g. np.int64).
    # Outer-fold IDs returned by NumPy can promote arithmetic results to np.int64,
    # so normalize explicitly to a native Python int.
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

class MealDS(Dataset):
    def __init__(self, df, tfm, mu, sd):
        self.df=df.reset_index(drop=True)
        self.tfm=tfm
        self.mu=np.asarray(mu,np.float32)
        self.sd=np.asarray(sd,np.float32)
    def __len__(self):
        return len(self.df)
    def __getitem__(self,i):
        r=self.df.iloc[i]
        p=Path(r["image_resolved_path"])
        if not p.exists():
            raise FileNotFoundError(p)
        x=self.tfm(Image.open(p).convert("RGB"))
        y=np.asarray([
            float(r["Carbs"]),
            float(r["Calories"]),
            float(r["Fat"]),
            float(r["Protein"]),
        ],dtype=np.float32)
        y=(y-self.mu)/self.sd
        return x, torch.from_numpy(y)

def train_transform():
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
    ])

def eval_transform():
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
    ])

def make_model(model_path, device):
    m=models.resnet50(weights=None)
    m.fc=nn.Linear(m.fc.in_features,4)
    try:
        state=torch.load(model_path,map_location="cpu",weights_only=True)
    except TypeError:
        state=torch.load(model_path,map_location="cpu")
    m.load_state_dict(state)

    # Freeze everything, then adapt only the top residual block + nutrient head.
    for p in m.parameters():
        p.requires_grad=False
    for p in m.layer4.parameters():
        p.requires_grad=True
    for p in m.fc.parameters():
        p.requires_grad=True

    return m.to(device)

def make_optimizer(model, lr_layer4, lr_fc, weight_decay):
    return torch.optim.AdamW([
        {"params":[p for p in model.layer4.parameters() if p.requires_grad],
         "lr":lr_layer4},
        {"params":[p for p in model.fc.parameters() if p.requires_grad],
         "lr":lr_fc},
    ], weight_decay=weight_decay)

def train_one_epoch(model, loader, optimizer, device):
    model.train()
    loss_fn=nn.SmoothL1Loss()
    total=0.0
    n=0
    for xb,yb in loader:
        xb=xb.to(device)
        yb=yb.to(device)
        optimizer.zero_grad(set_to_none=True)
        pred=model(xb)
        loss=loss_fn(pred,yb)
        loss.backward()
        optimizer.step()
        total += float(loss.detach().cpu())*len(xb)
        n += len(xb)
    return total/max(n,1)

def predict_standardized(model, loader, device):
    model.eval()
    preds=[]
    ys=[]
    with torch.no_grad():
        for xb,yb in loader:
            pred=model(xb.to(device)).detach().cpu().numpy()
            preds.append(pred)
            ys.append(yb.numpy())
    return np.vstack(ys),np.vstack(preds)

def macro_std_rmse(y,p):
    # all four outputs are in the frozen Nutrition5k standardized scale
    return float(np.sqrt(np.mean((np.asarray(y)-np.asarray(p))**2)))

def fit_with_early_stopping(model_path, tr, va, mu, sd, device, batch_size,
                            workers, seed, max_epochs, patience,
                            lr_layer4, lr_fc, weight_decay):
    set_seed(seed)
    model=make_model(model_path,device)
    opt=make_optimizer(model,lr_layer4,lr_fc,weight_decay)

    tr_loader=DataLoader(
        MealDS(tr,train_transform(),mu,sd),
        batch_size=batch_size,shuffle=True,num_workers=workers
    )
    va_loader=DataLoader(
        MealDS(va,eval_transform(),mu,sd),
        batch_size=batch_size,shuffle=False,num_workers=workers
    )

    best_epoch=1
    best_score=np.inf
    best_state=None
    wait=0
    history=[]

    for epoch in range(1,max_epochs+1):
        train_loss=train_one_epoch(model,tr_loader,opt,device)
        yv,pv=predict_standardized(model,va_loader,device)
        score=macro_std_rmse(yv,pv)
        history.append({
            "epoch":epoch,
            "train_SmoothL1":train_loss,
            "val_macro_standardized_RMSE":score
        })

        if score < best_score - 1e-6:
            best_score=score
            best_epoch=epoch
            best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            wait=0
        else:
            wait += 1

        if epoch>=3 and wait>=patience:
            break

    return best_epoch,best_score,pd.DataFrame(history)

def refit_and_predict(model_path, train_df, test_df, mu, sd, device, batch_size,
                      workers, seed, epochs, lr_layer4, lr_fc, weight_decay):
    set_seed(seed)
    model=make_model(model_path,device)
    opt=make_optimizer(model,lr_layer4,lr_fc,weight_decay)

    tr_loader=DataLoader(
        MealDS(train_df,train_transform(),mu,sd),
        batch_size=batch_size,shuffle=True,num_workers=workers
    )
    te_loader=DataLoader(
        MealDS(test_df,eval_transform(),mu,sd),
        batch_size=batch_size,shuffle=False,num_workers=workers
    )

    for _ in range(epochs):
        train_one_epoch(model,tr_loader,opt,device)

    yt,pt=predict_standardized(model,te_loader,device)
    raw=pt*sd+mu
    raw=np.maximum(raw,0.0)
    return raw

def agreement(y,p):
    y=np.asarray(y,float); p=np.asarray(p,float)
    return {
        "RMSE_discrepancy":float(np.sqrt(mean_squared_error(y,p))),
        "MAE_discrepancy":float(mean_absolute_error(y,p)),
        "mean_bias_pred_minus_logged":float(np.mean(p-y)),
        "R2_vs_logged":float(r2_score(y,p)),
        "Pearson_r":float(pearsonr(y,p).statistic)
            if np.std(y)>0 and np.std(p)>0 else np.nan,
        "Spearman_rho":float(spearmanr(y,p).statistic)
            if np.std(y)>0 and np.std(p)>0 else np.nan,
    }

def bootstrap_compare(df, target, pred_ft, pred_probe, pred_raw, n_boot, seed):
    pids=np.array(sorted(df["participant"].unique()))
    by_pid={pid:df.index[df["participant"]==pid].to_numpy() for pid in pids}
    rng=np.random.default_rng(seed)
    rows=[]
    for b in range(n_boot):
        sampled=rng.choice(pids,size=len(pids),replace=True)
        idx=np.concatenate([by_pid[p] for p in sampled])
        z=df.loc[idx]
        y=z[target].to_numpy(float)

        rmse_ft=np.sqrt(mean_squared_error(y,z[pred_ft]))
        rmse_probe=np.sqrt(mean_squared_error(y,z[pred_probe]))
        rmse_raw=np.sqrt(mean_squared_error(y,z[pred_raw]))

        rows.append({
            "replicate":b,
            "delta_RMSE_finetune_minus_probe":float(rmse_ft-rmse_probe),
            "delta_RMSE_finetune_minus_raw":float(rmse_ft-rmse_raw),
        })
    return pd.DataFrame(rows)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",default=r"D:\DigitalDiet\Nutrition5k\raw\CGMacros")
    ap.add_argument("--nutrition5k-root",default=r"D:\DigitalDiet\Nutrition5k")
    ap.add_argument("--device",default="cpu",choices=["cpu","cuda","auto","dml"])
    ap.add_argument("--batch-size",type=int,default=16)
    ap.add_argument("--workers",type=int,default=0)
    ap.add_argument("--seed",type=int,default=20260927)
    ap.add_argument("--max-epochs",type=int,default=12)
    ap.add_argument("--patience",type=int,default=3)
    ap.add_argument("--lr-layer4",type=float,default=1e-5)
    ap.add_argument("--lr-fc",type=float,default=1e-4)
    ap.add_argument("--weight-decay",type=float,default=1e-4)
    ap.add_argument("--n-boot",type=int,default=5000)
    args=ap.parse_args()

    root=Path(args.root)
    n5k=Path(args.nutrition5k_root)

    data_path=root/"CGMacros_Stage1B_ImageNutrition"/"image_nutrition_predictions_1378.csv"
    fold_path=root/"CGMacros_Stage1A_Logged_Benchmark"/"FROZEN_OUTER_FOLD_ASSIGNMENT.csv"
    probe_path=root/"CGMacros_Stage3B_FrozenBackbone_LinearProbe"/"outer_test_probe_nutrition_predictions.csv"
    model_path=n5k/"Stage1_1"/"FINAL_TEST"/"final_model.pt"
    manifest_path=n5k/"Stage1_1"/"stage1_manifest.csv"

    for p in [data_path,fold_path,probe_path,model_path,manifest_path]:
        if not p.exists():
            raise FileNotFoundError(p)

    d=pd.read_csv(data_path,low_memory=False)
    folds=pd.read_csv(fold_path,low_memory=False)
    probe=pd.read_csv(probe_path,low_memory=False)
    man=pd.read_csv(manifest_path,low_memory=False)

    d["timestamp"]=pd.to_datetime(d["timestamp"],errors="coerce").astype(str)
    folds["timestamp"]=pd.to_datetime(folds["timestamp"],errors="coerce").astype(str)
    probe["timestamp"]=pd.to_datetime(probe["timestamp"],errors="coerce").astype(str)

    d=d.merge(
        folds[["participant","timestamp","outer_fold"]],
        on=["participant","timestamp"],
        how="left",validate="one_to_one"
    )
    if len(d)!=1378 or d["participant"].nunique()!=45:
        raise RuntimeError("Unexpected frozen CGMacros cohort.")
    if d["outer_fold"].isna().any():
        raise RuntimeError("Missing frozen outer-fold assignments.")

    # Reconstruct the exact frozen Nutrition5k target standardization.
    n5k_train=man[man["official_split"]=="train"].copy()
    if len(n5k_train)!=2755:
        raise RuntimeError(f"Expected 2755 Nutrition5k train dishes, found {len(n5k_train)}")
    mu=n5k_train[SRC_TARGETS].mean().to_numpy(np.float32)
    sd=n5k_train[SRC_TARGETS].std(ddof=0).replace(0,1).to_numpy(np.float32)

    if args.device=="auto":
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif args.device=="cpu":
        device=torch.device("cpu")
    elif args.device=="cuda":
        device=torch.device("cuda")
    else:
        import torch_directml
        device=torch_directml.device()

    outdir=root/"CGMacros_Stage3C_PartialFineTune_NutrientGate"
    outdir.mkdir(parents=True,exist_ok=True)

    test_rows=[]
    history_rows=[]
    selected=[]

    for fold in sorted(d["outer_fold"].astype(int).unique()):
        fold = int(fold)
        outer_train=d[d["outer_fold"].astype(int)!=fold].copy().reset_index(drop=True)
        outer_test=d[d["outer_fold"].astype(int)==fold].copy().reset_index(drop=True)

        # Deterministic participant-level validation split chosen without outcomes.
        gkf=GroupKFold(n_splits=5)
        groups=outer_train["participant"].astype(str).to_numpy()
        splits=list(gkf.split(outer_train,groups=groups))
        split_idx=(int(fold)-1)%len(splits)
        sub_idx,val_idx=splits[split_idx]

        subtrain=outer_train.iloc[sub_idx].copy().reset_index(drop=True)
        val=outer_train.iloc[val_idx].copy().reset_index(drop=True)

        if set(subtrain["participant"]) & set(val["participant"]):
            raise RuntimeError(f"Fold {fold}: inner participant leakage.")
        if set(outer_train["participant"]) & set(outer_test["participant"]):
            raise RuntimeError(f"Fold {fold}: outer participant leakage.")

        print(
            f"OUTER FOLD {fold}: subtrain={len(subtrain)} ({subtrain['participant'].nunique()} p), "
            f"val={len(val)} ({val['participant'].nunique()} p), "
            f"outer test={len(outer_test)} ({outer_test['participant'].nunique()} p)"
        )

        best_epoch,best_val,hist=fit_with_early_stopping(
            model_path,subtrain,val,mu,sd,device,args.batch_size,args.workers,
            args.seed+fold*100,args.max_epochs,args.patience,
            args.lr_layer4,args.lr_fc,args.weight_decay
        )
        hist["outer_fold"]=int(fold)
        history_rows.append(hist)

        selected.append({
            "outer_fold":int(fold),
            "best_epoch":int(best_epoch),
            "best_val_macro_standardized_RMSE":float(best_val),
            "subtrain_meals":int(len(subtrain)),
            "val_meals":int(len(val)),
            "outer_train_meals":int(len(outer_train)),
            "outer_test_meals":int(len(outer_test)),
        })

        print(f"  selected epoch={best_epoch}, val macro std RMSE={best_val:.4f}")

        pred=refit_and_predict(
            model_path,outer_train,outer_test,mu,sd,device,args.batch_size,args.workers,
            args.seed+fold*1000,best_epoch,
            args.lr_layer4,args.lr_fc,args.weight_decay
        )

        for i,r in outer_test.iterrows():
            test_rows.append({
                "participant":r["participant"],
                "timestamp":r["timestamp"],
                "outer_fold":int(fold),
                "Carbs":float(r["Carbs"]),
                "Calories":float(r["Calories"]),
                "Fat":float(r["Fat"]),
                "Protein":float(r["Protein"]),
                "raw_Carbs":float(r["image_pred_Carbs"]),
                "raw_Calories":float(r["image_pred_Calories"]),
                "raw_Fat":float(r["image_pred_Fat"]),
                "raw_Protein":float(r["image_pred_Protein"]),
                "finetune_Carbs":float(pred[i,0]),
                "finetune_Calories":float(pred[i,1]),
                "finetune_Fat":float(pred[i,2]),
                "finetune_Protein":float(pred[i,3]),
            })

    ft=pd.DataFrame(test_rows)
    if len(ft)!=1378:
        raise RuntimeError(f"Expected 1378 outer-test predictions, found {len(ft)}")

    # Add the already-honest Stage3B probe predictions for paired comparison.
    pkeep=[
        "participant","timestamp","outer_fold",
        "probe_Carbs","probe_Calories","probe_Fat","probe_Protein"
    ]
    ft=ft.merge(probe[pkeep],on=["participant","timestamp","outer_fold"],
                how="left",validate="one_to_one")
    if ft[[PROBE_COLS[t] for t in CG_TARGETS]].isna().any().any():
        raise RuntimeError("Missing Stage3B probe predictions after merge.")

    results={}
    boot_all=[]

    for j,target in enumerate(CG_TARGETS):
        raw_col=f"raw_{target}"
        ft_col=f"finetune_{target}"
        probe_col=PROBE_COLS[target]

        raw_m=agreement(ft[target],ft[raw_col])
        probe_m=agreement(ft[target],ft[probe_col])
        ft_m=agreement(ft[target],ft[ft_col])

        boot=bootstrap_compare(
            ft,target,ft_col,probe_col,raw_col,args.n_boot,args.seed+j*100
        )
        boot["nutrient"]=target
        boot_all.append(boot)

        results[target]={
            "raw_zero_shot":raw_m,
            "frozen_backbone_linear_probe":probe_m,
            "partial_finetune_layer4_plus_fc":ft_m,
            "delta_RMSE_finetune_minus_probe":
                ft_m["RMSE_discrepancy"]-probe_m["RMSE_discrepancy"],
            "delta_RMSE_finetune_minus_probe_95CI":[
                float(boot["delta_RMSE_finetune_minus_probe"].quantile(.025)),
                float(boot["delta_RMSE_finetune_minus_probe"].quantile(.975))
            ],
            "delta_RMSE_finetune_minus_raw":
                ft_m["RMSE_discrepancy"]-raw_m["RMSE_discrepancy"],
            "delta_RMSE_finetune_minus_raw_95CI":[
                float(boot["delta_RMSE_finetune_minus_raw"].quantile(.025)),
                float(boot["delta_RMSE_finetune_minus_raw"].quantile(.975))
            ]
        }

    ft.to_csv(outdir/"outer_test_partial_finetune_nutrient_predictions.csv",index=False)
    pd.concat(history_rows,ignore_index=True).to_csv(outdir/"epoch_selection_histories.csv",index=False)
    pd.DataFrame(selected).to_csv(outdir/"selected_epochs.csv",index=False)
    pd.concat(boot_all,ignore_index=True).to_csv(outdir/"participant_cluster_bootstrap_draws.csv",index=False)

    key={
        "n_meals":1378,
        "n_participants":45,
        "purpose":"Nutrient-only gate before any downstream PPGR use.",
        "initialization":"Frozen Nutrition5k Stage1.1 ResNet50 final model.",
        "trainable_layers":"layer4 + fc only; all earlier ResNet50 layers frozen.",
        "target_scale":"Nutrition5k official-train target mean/SD, preserving source-head coordinate system.",
        "loss":"SmoothL1",
        "optimizer":"AdamW",
        "lr_layer4":args.lr_layer4,
        "lr_fc":args.lr_fc,
        "weight_decay":args.weight_decay,
        "max_epochs":args.max_epochs,
        "patience":args.patience,
        "epoch_selection":"Participant-level inner validation inside each outer-training fold; then refit from source initialization on all outer-training participants for the selected epoch count.",
        "outer_test_rule":"Held-out participants never contribute to fine-tuning or epoch selection.",
        "nonnegative_constraint":"Outer-test adapted nutrient predictions clipped at 0.",
        "nutrient_results":results
    }

    (outdir/"stage3C_nutrient_gate_results.json").write_text(
        json.dumps(key,indent=2,ensure_ascii=False),encoding="utf-8"
    )

    print("\nSTAGE 3C NUTRIENT GATE RESULTS")
    compact={
        k:{
            "RMSE_raw":v["raw_zero_shot"]["RMSE_discrepancy"],
            "RMSE_probe":v["frozen_backbone_linear_probe"]["RMSE_discrepancy"],
            "RMSE_finetune":v["partial_finetune_layer4_plus_fc"]["RMSE_discrepancy"],
            "Pearson_finetune":v["partial_finetune_layer4_plus_fc"]["Pearson_r"],
            "delta_RMSE_finetune_minus_probe":v["delta_RMSE_finetune_minus_probe"],
            "delta_RMSE_finetune_minus_probe_95CI":v["delta_RMSE_finetune_minus_probe_95CI"]
        }
        for k,v in results.items()
    }
    print(json.dumps(compact,indent=2,ensure_ascii=False))
    print("\nWrote:",outdir)

if __name__=="__main__":
    main()
