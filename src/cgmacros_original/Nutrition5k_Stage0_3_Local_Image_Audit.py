# Nutrition5k Stage 0.3 local image audit
# Checks: readability, dimensions, file size, SHA-256 exact duplicates,
# perceptual hash, brightness/contrast/sharpness heuristics,
# official RGB split linkage, and cross-split near-duplicate screening.
#
# Requirements:
#   pip install pillow pandas numpy imagehash tqdm
#
# Run from:
#   D:\DigitalDiet\Nutrition5k
#
# Expected folders:
#   .\metadata\
#   .\dish_ids\
#   .\realsense_overhead_rgb\dish_xxx\rgb.png

from pathlib import Path
import re, csv, json, hashlib, math
import pandas as pd
import numpy as np
from PIL import Image, ImageOps, ImageDraw, ImageFont
import imagehash
from tqdm import tqdm

ROOT = Path(r"D:\DigitalDiet\Nutrition5k")
IMG_ROOT = ROOT / "realsense_overhead_rgb"
META_ROOT = ROOT / "metadata"
IDS_ROOT = ROOT / "dish_ids"
OUT = ROOT / "Stage0_3_ImageAudit"
OUT.mkdir(parents=True, exist_ok=True)

def read_ids(path):
    if not path.exists():
        return set()
    return {x.strip() for x in path.read_text(encoding="utf-8").splitlines() if x.strip()}

rgb_train = read_ids(IDS_ROOT / "splits" / "rgb_train_ids.txt")
rgb_test  = read_ids(IDS_ROOT / "splits" / "rgb_test_ids.txt")

def parse_cafe_csv(path, cafe):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = next(csv.reader([line]))
            dish_id = parts[0]
            vals = [float(x) for x in parts[1:6]]
            rows.append({
                "dish_id": dish_id,
                "cafe": cafe,
                "total_calories": vals[0],
                "total_mass": vals[1],
                "total_fat": vals[2],
                "total_carb": vals[3],
                "total_protein": vals[4],
            })
    return pd.DataFrame(rows)

meta = pd.concat([
    parse_cafe_csv(META_ROOT / "dish_metadata_cafe1.csv", 1),
    parse_cafe_csv(META_ROOT / "dish_metadata_cafe2.csv", 2),
], ignore_index=True)

def split_name(dish_id):
    if dish_id in rgb_train:
        return "train"
    if dish_id in rgb_test:
        return "test"
    return "not_in_official_rgb_split"

meta["rgb_split"] = meta["dish_id"].map(split_name)

img_paths = sorted(IMG_ROOT.glob("dish_*/rgb.png"))

records = []
for p in tqdm(img_paths, desc="Auditing images"):
    dish_id = p.parent.name
    rec = {"dish_id": dish_id, "path": str(p)}
    try:
        size_bytes = p.stat().st_size
        rec["size_bytes"] = size_bytes
        with p.open("rb") as f:
            rec["sha256"] = hashlib.sha256(f.read()).hexdigest()

        with Image.open(p) as im:
            im.verify()
        with Image.open(p) as im:
            im = im.convert("RGB")
            rec["width"], rec["height"] = im.size
            arr = np.asarray(im, dtype=np.float32)
            gray = np.asarray(ImageOps.grayscale(im), dtype=np.float32)

            rec["mean_brightness"] = float(gray.mean())
            rec["contrast_sd"] = float(gray.std())

            # Simple sharpness proxy: mean squared first differences
            dx = np.diff(gray, axis=1)
            dy = np.diff(gray, axis=0)
            rec["sharpness_energy"] = float((np.mean(dx*dx) + np.mean(dy*dy)) / 2)

            rec["phash"] = str(imagehash.phash(im))
            rec["readable"] = True
    except Exception as e:
        rec["readable"] = False
        rec["error"] = repr(e)
    records.append(rec)

img = pd.DataFrame(records)
df = meta.merge(img, on="dish_id", how="left")
df["has_rgb"] = df["path"].notna()

# Heuristic flags are descriptive, not deletion rules.
df["flag_tiny_file"] = df["size_bytes"].fillna(0) < 20_000
df["flag_dark"] = df["mean_brightness"].fillna(999) < 35
df["flag_bright"] = df["mean_brightness"].fillna(-1) > 235
df["flag_low_contrast"] = df["contrast_sd"].fillna(999) < 20
df["flag_low_sharpness"] = df["sharpness_energy"].fillna(999999) < 80
df["flag_nonstandard_size"] = False
if df["width"].notna().any():
    common_size = (
        df.loc[df["has_rgb"], ["width","height"]]
          .value_counts()
          .idxmax()
    )
    df["flag_nonstandard_size"] = df["has_rgb"] & (
        (df["width"] != common_size[0]) | (df["height"] != common_size[1])
    )
else:
    common_size = (None, None)

# Exact duplicate image groups
dups = (
    df[df["has_rgb"]]
    .groupby("sha256")
    .filter(lambda g: len(g) > 1)
    .sort_values(["sha256","dish_id"])
)
dups.to_csv(OUT / "exact_duplicate_images.csv", index=False)

# Cross-split pHash near-duplicates (Hamming <= 4)
valid = df[df["has_rgb"] & df["phash"].notna() & df["rgb_split"].isin(["train","test"])].copy()
train = valid[valid["rgb_split"]=="train"][["dish_id","phash","path"]].to_records(index=False)
test  = valid[valid["rgb_split"]=="test"][["dish_id","phash","path"]].to_records(index=False)

def hex_to_int(h):
    return int(h, 16)

train_hash = [(a, hex_to_int(b), c) for a,b,c in train]
test_hash  = [(a, hex_to_int(b), c) for a,b,c in test]

near = []
for did_t, h_t, p_t in tqdm(test_hash, desc="Cross-split pHash screen"):
    for did_r, h_r, p_r in train_hash:
        dist = (h_t ^ h_r).bit_count()
        if dist <= 4:
            near.append({
                "test_dish_id": did_t,
                "train_dish_id": did_r,
                "phash_hamming": dist,
                "test_path": p_t,
                "train_path": p_r
            })
near_df = pd.DataFrame(near).sort_values(["phash_hamming","test_dish_id"]) if near else pd.DataFrame(
    columns=["test_dish_id","train_dish_id","phash_hamming","test_path","train_path"]
)
near_df.to_csv(OUT / "cross_split_near_duplicates_phash_le4.csv", index=False)

# QC flags
flag_cols = [
    "flag_tiny_file","flag_dark","flag_bright",
    "flag_low_contrast","flag_low_sharpness","flag_nonstandard_size"
]
df["qc_flag_count"] = df[flag_cols].sum(axis=1)
qc = df[df["has_rgb"] & (df["qc_flag_count"] > 0)].copy()
qc.to_csv(OUT / "image_qc_flags.csv", index=False)

# Primary analysis candidate list
primary = df[
    (df["cafe"]==1) &
    (df["rgb_split"].isin(["train","test"])) &
    (df["has_rgb"]) &
    (df["readable"]==True)
].copy()
primary.to_csv(OUT / "primary_visual_dataset.csv", index=False)

# Full audit
df.to_csv(OUT / "image_audit_full_5006.csv", index=False)

# Create small QC contact sheet (up to 48 most-flagged)
def contact_sheet(rows, out_path, max_n=48):
    rows = rows.sort_values(["qc_flag_count","size_bytes"], ascending=[False, True]).head(max_n)
    thumbs = []
    for _, r in rows.iterrows():
        try:
            im = Image.open(r["path"]).convert("RGB")
            im.thumbnail((220, 160))
            canvas = Image.new("RGB", (240, 200), "white")
            canvas.paste(im, ((240-im.width)//2, 5))
            d = ImageDraw.Draw(canvas)
            txt = f'{r["dish_id"]}\nflags={int(r["qc_flag_count"])}'
            d.text((5, 170), txt, fill="black")
            thumbs.append(canvas)
        except Exception:
            pass
    if not thumbs:
        return
    cols = 4
    rows_n = math.ceil(len(thumbs)/cols)
    sheet = Image.new("RGB", (cols*240, rows_n*200), "white")
    for i, im in enumerate(thumbs):
        sheet.paste(im, ((i%cols)*240, (i//cols)*200))
    sheet.save(out_path, quality=90)

contact_sheet(qc, OUT / "qc_contact_sheet.jpg")

summary = {
    "n_metadata_dishes": int(len(meta)),
    "n_rgb_files_found": int(len(img_paths)),
    "n_rgb_unique_dishes": int(img["dish_id"].nunique()) if len(img) else 0,
    "n_unreadable": int((img["readable"]==False).sum()) if len(img) else 0,
    "common_resolution": [int(common_size[0]), int(common_size[1])] if common_size[0] is not None else None,
    "n_primary_cafe1_official_split_readable": int(len(primary)),
    "n_exact_duplicate_sha_groups": int(dups["sha256"].nunique()) if len(dups) else 0,
    "n_exact_duplicate_images": int(len(dups)),
    "n_cross_split_phash_pairs_le4": int(len(near_df)),
    "qc_flag_counts": {c: int(df[c].sum()) for c in flag_cols},
    "notes": [
        "QC thresholds are screening heuristics only; do not delete images solely from these flags.",
        "Primary dataset is Cafe1 + official RGB split + existing readable overhead RGB.",
        "Cross-split pHash <=4 is a near-duplicate screening rule and requires manual review before any exclusion."
    ]
}
(OUT / "stage0_3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

print(json.dumps(summary, indent=2))
print(f"\nOutputs written to: {OUT}")
