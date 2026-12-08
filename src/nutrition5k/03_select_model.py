from pathlib import Path
import argparse, json

def load_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root", default=r"D:\DigitalDiet\Nutrition5k")
    args=ap.parse_args()
    root=Path(args.root)/"Stage1_1"
    r=load_json(root/"dev_resnet50"/"run_summary.json")
    e=load_json(root/"dev_efficientnet_b0"/"run_summary.json")
    rr=float(r["best_val_carb_rmse"]); ee=float(e["best_val_carb_rmse"])
    rel=abs(rr-ee)/min(rr,ee)
    if rel < 0.01:
        winner="efficientnet_b0"
        reason="Validation carbohydrate RMSE differs by <1%; frozen tie-break chooses lighter EfficientNet-B0."
    else:
        winner="resnet50" if rr < ee else "efficientnet_b0"
        reason="Lower validation carbohydrate RMSE under the frozen selection rule."
    chosen=r if winner=="resnet50" else e
    out={"selected_model":winner,"selected_epoch":int(chosen["best_epoch"]),
         "resnet50_val_carb_rmse":rr,"efficientnet_b0_val_carb_rmse":ee,
         "relative_difference":rel,"reason":reason}
    (root/"MODEL_SELECTION_FROZEN.json").write_text(json.dumps(out,indent=2),encoding="utf-8")
    print(json.dumps(out,indent=2))
if __name__=="__main__":
    main()
