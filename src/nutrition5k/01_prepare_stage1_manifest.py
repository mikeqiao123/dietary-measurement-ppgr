from pathlib import Path
import argparse, csv, hashlib, json
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

def read_ids(p):
    return {x.strip() for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()}

def parse_cafe1(path):
    rows=[]
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = next(csv.reader([line]))
            dish_id = parts[0]
            kcal, mass, fat, carb, protein = map(float, parts[1:6])
            rem = parts[6:]
            sig=[]
            for i in range(0, len(rem), 7):
                ingredient_id = rem[i]
                ingredient_mass = round(float(rem[i+2]), 4)
                sig.append((ingredient_id, ingredient_mass))
            sig = tuple(sorted(sig))
            rows.append({
                "dish_id": dish_id,
                "kcal": kcal,
                "mass_g": mass,
                "fat_g": fat,
                "carb_g": carb,
                "protein_g": protein,
                "recipe_group": hashlib.sha1(repr(sig).encode("utf-8")).hexdigest()[:16],
            })
    return pd.DataFrame(rows)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root", default=r"D:\DigitalDiet\Nutrition5k")
    ap.add_argument("--seed", type=int, default=20260924)
    args=ap.parse_args()

    root=Path(args.root)
    meta=parse_cafe1(root/"metadata"/"dish_metadata_cafe1.csv")
    train_ids=read_ids(root/"dish_ids"/"splits"/"rgb_train_ids.txt")
    test_ids=read_ids(root/"dish_ids"/"splits"/"rgb_test_ids.txt")

    def img_path(d):
        return root/"realsense_overhead_rgb"/d/"rgb.png"

    meta["image_path"] = meta["dish_id"].map(lambda d: str(img_path(d)))
    meta["has_rgb"] = meta["dish_id"].map(lambda d: img_path(d).exists())
    meta["official_split"] = meta["dish_id"].map(
        lambda d: "train" if d in train_ids else ("test" if d in test_ids else "none")
    )

    df = meta[(meta["has_rgb"]) & (meta["official_split"].isin(["train","test"]))].copy()

    # Frozen count checks
    counts = df["official_split"].value_counts().to_dict()
    if len(df) != 3262 or counts.get("train",0) != 2755 or counts.get("test",0) != 507:
        raise RuntimeError(f"Frozen dataset count mismatch: total={len(df)}, counts={counts}")

    dev = df[df["official_split"]=="train"].copy()
    test = df[df["official_split"]=="test"].copy()

    # Stratify by carbohydrate decile, group by exact recipe.
    dev["carb_bin"] = pd.qcut(dev["carb_g"], q=10, labels=False, duplicates="drop")
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=args.seed)
    dev["dev_fold"] = -1
    X = dev[["dish_id"]]
    y = dev["carb_bin"]
    groups = dev["recipe_group"]
    for fold, (_, va) in enumerate(sgkf.split(X, y, groups)):
        dev.iloc[va, dev.columns.get_loc("dev_fold")] = fold

    dev["analysis_split"] = dev["dev_fold"].map(lambda x: "val" if x == 0 else "train")
    test["dev_fold"] = -1
    test["analysis_split"] = "test"

    out = pd.concat([dev, test], ignore_index=True)
    outdir=root/"Stage1_1"
    outdir.mkdir(exist_ok=True)
    out.to_csv(outdir/"stage1_manifest.csv", index=False)

    # leakage checks
    tr=set(out.loc[out.analysis_split=="train","recipe_group"])
    va=set(out.loc[out.analysis_split=="val","recipe_group"])
    if tr & va:
        raise RuntimeError("Recipe-group leakage detected in internal train/val split.")

    summary={
        "seed": args.seed,
        "total": int(len(out)),
        "official_train": int((out.official_split=="train").sum()),
        "official_test": int((out.official_split=="test").sum()),
        "internal_train": int((out.analysis_split=="train").sum()),
        "internal_val": int((out.analysis_split=="val").sum()),
        "internal_test": int((out.analysis_split=="test").sum()),
        "train_val_recipe_overlap_groups": int(len(tr & va)),
        "target_columns": ["carb_g","kcal","fat_g","protein_g"]
    }
    (outdir/"stage1_manifest_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("Wrote:", outdir/"stage1_manifest.csv")

if __name__ == "__main__":
    main()
