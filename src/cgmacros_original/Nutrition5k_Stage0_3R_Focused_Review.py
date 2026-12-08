# Nutrition5k Stage 0.3R focused review
# Purpose: correct over-sensitive QC flags from Stage 0.3 and create targeted
# contact sheets for only the images/pairs that actually need manual review.
#
# Requirements:
#   pip install pillow pandas numpy imagehash tqdm
#
# Run from:
#   D:\DigitalDiet\Nutrition5k
#
# Expected:
#   .\metadata\
#   .\dish_ids\
#   .\realsense_overhead_rgb\
#   .\Stage0_3_ImageAudit\

from pathlib import Path
import csv, math, hashlib, json
import pandas as pd
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(r"D:\DigitalDiet\Nutrition5k")
IMG_ROOT = ROOT / "realsense_overhead_rgb"
AUDIT = ROOT / "Stage0_3_ImageAudit"
META = ROOT / "metadata"
OUT = ROOT / "Stage0_3R_FocusedReview"
OUT.mkdir(parents=True, exist_ok=True)

full = pd.read_csv(AUDIT / "image_audit_full_5006.csv")
near = pd.read_csv(AUDIT / "cross_split_near_duplicates_phash_le4.csv")

# Restrict quality review to images that actually exist.
img = full[full["has_rgb"] == True].copy()
primary = img[(img["cafe"] == 1) & (img["rgb_split"].isin(["train","test"]))].copy()

# Rank-based review rather than hard delete thresholds.
for col in ["size_bytes","mean_brightness","contrast_sd","sharpness_energy"]:
    img[f"{col}_pct_rank"] = img[col].rank(pct=True, method="average")

# A conservative set for manual inspection only.
img["review_low_sharpness"] = img["sharpness_energy_pct_rank"] <= 0.01
img["review_low_contrast"] = img["contrast_sd_pct_rank"] <= 0.01
img["review_dark_extreme"] = img["mean_brightness_pct_rank"] <= 0.01
img["review_bright_extreme"] = img["mean_brightness_pct_rank"] >= 0.99
img["review_small_file"] = img["size_bytes_pct_rank"] <= 0.01
review_cols = [
    "review_low_sharpness","review_low_contrast","review_dark_extreme",
    "review_bright_extreme","review_small_file"
]
img["focused_review_flag_count"] = img[review_cols].sum(axis=1)
img.to_csv(OUT / "image_quality_ranked_3490.csv", index=False)

review = img[img["focused_review_flag_count"] > 0].copy()
review.to_csv(OUT / "focused_quality_review_candidates.csv", index=False)

def draw_label(canvas, text):
    d = ImageDraw.Draw(canvas)
    d.rectangle((0, 165, 260, 220), fill="white")
    d.text((5, 170), text, fill="black")

def make_contact_sheet(df, out_path, max_n=80, cols=4):
    if df.empty:
        return
    imgs = []
    for _, r in df.head(max_n).iterrows():
        try:
            im = Image.open(r["path"]).convert("RGB")
            im.thumbnail((245, 155))
            canvas = Image.new("RGB", (260, 220), "white")
            canvas.paste(im, ((260-im.width)//2, 5))
            label = (
                f'{r["dish_id"]}\n'
                f'sharp={r["sharpness_energy"]:.1f} '
                f'bright={r["mean_brightness"]:.1f}\n'
                f'contrast={r["contrast_sd"]:.1f}'
            )
            draw_label(canvas, label)
            imgs.append(canvas)
        except Exception:
            pass
    rows = math.ceil(len(imgs)/cols)
    sheet = Image.new("RGB", (cols*260, rows*220), "white")
    for i, im in enumerate(imgs):
        sheet.paste(im, ((i%cols)*260, (i//cols)*220))
    sheet.save(out_path, quality=92)

# Quality sheets by type
make_contact_sheet(
    img.sort_values("sharpness_energy").head(40),
    OUT / "01_lowest_sharpness_40.jpg"
)
make_contact_sheet(
    img.sort_values("contrast_sd").head(40),
    OUT / "02_lowest_contrast_40.jpg"
)
make_contact_sheet(
    img.sort_values("mean_brightness").head(20),
    OUT / "03_darkest_20.jpg"
)
make_contact_sheet(
    img.sort_values("mean_brightness", ascending=False).head(20),
    OUT / "04_brightest_20.jpg"
)

# Build recipe signatures from metadata and identify exact-recipe train/test overlap.
def parse_recipe_rows(path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = next(csv.reader([line]))
            dish_id = parts[0]
            rem = parts[6:]
            sig = []
            for i in range(0, len(rem), 7):
                ingr_id = rem[i]
                mass = round(float(rem[i+2]), 4)
                sig.append((ingr_id, mass))
            rows.append((dish_id, tuple(sorted(sig))))
    return rows

recipes = dict(parse_recipe_rows(META / "dish_metadata_cafe1.csv"))
lookup = full.set_index("dish_id")
sig_to_ids = {}
for dish_id, sig in recipes.items():
    if dish_id not in lookup.index:
        continue
    row = lookup.loc[dish_id]
    if not bool(row["has_rgb"]) or row["rgb_split"] not in ["train","test"]:
        continue
    sig_to_ids.setdefault(sig, []).append(dish_id)

overlap_rows = []
g = 0
for sig, ids in sig_to_ids.items():
    splits = {lookup.loc[x, "rgb_split"] for x in ids}
    if {"train","test"}.issubset(splits):
        g += 1
        gid = f"ROG_{g:03d}"
        for x in ids:
            overlap_rows.append({
                "recipe_group": gid,
                "dish_id": x,
                "rgb_split": lookup.loc[x, "rgb_split"],
                "path": lookup.loc[x, "path"],
                "recipe_signature_sha1": hashlib.sha1(repr(sig).encode()).hexdigest()[:12]
            })
overlap = pd.DataFrame(overlap_rows)
overlap.to_csv(OUT / "exact_recipe_cross_split_groups.csv", index=False)

# Recipe-overlap contact sheets: each group is shown together.
def recipe_sheets(overlap, per_sheet_groups=12):
    if overlap.empty:
        return
    groups = list(overlap.groupby("recipe_group"))
    for start in range(0, len(groups), per_sheet_groups):
        block = groups[start:start+per_sheet_groups]
        group_canvases = []
        for gid, gg in block:
            thumbs = []
            for _, r in gg.iterrows():
                try:
                    im = Image.open(r["path"]).convert("RGB")
                    im.thumbnail((180, 125))
                    c = Image.new("RGB", (190, 160), "white")
                    c.paste(im, ((190-im.width)//2, 3))
                    d = ImageDraw.Draw(c)
                    d.text((4,132), f'{r["dish_id"]}\n{r["rgb_split"]}', fill="black")
                    thumbs.append(c)
                except Exception:
                    pass
            if not thumbs:
                continue
            gc = Image.new("RGB", (max(190*len(thumbs), 400), 190), "white")
            d = ImageDraw.Draw(gc)
            d.text((4,2), gid, fill="black")
            for i,t in enumerate(thumbs):
                gc.paste(t,(i*190,25))
            group_canvases.append(gc)
        if not group_canvases:
            continue
        width = max(x.width for x in group_canvases)
        height = sum(x.height for x in group_canvases)
        sheet = Image.new("RGB",(width,height),"white")
        y=0
        for gc in group_canvases:
            sheet.paste(gc,(0,y)); y += gc.height
        sheet.save(OUT / f"recipe_overlap_groups_{start+1:03d}_{start+len(block):03d}.jpg", quality=92)

recipe_sheets(overlap)

# pHash candidate pair sheets. These are screening candidates, NOT automatic duplicates.
def pair_sheets(near, pairs_per_sheet=20):
    if near.empty:
        return
    for start in range(0, len(near), pairs_per_sheet):
        block = near.iloc[start:start+pairs_per_sheet]
        rows = []
        for _, r in block.iterrows():
            pair = Image.new("RGB", (800, 220), "white")
            d = ImageDraw.Draw(pair)
            for j, (label, pth, did) in enumerate([
                ("TEST", r["test_path"], r["test_dish_id"]),
                ("TRAIN", r["train_path"], r["train_dish_id"])
            ]):
                try:
                    im = Image.open(pth).convert("RGB")
                    im.thumbnail((360,170))
                    x = 10 + j*395
                    pair.paste(im,(x+(360-im.width)//2,10))
                    d.text((x,185),f'{label}: {did}',fill="black")
                except Exception:
                    pass
            d.text((650,200),f'pHash H={int(r["phash_hamming"])}',fill="black")
            rows.append(pair)
        sheet = Image.new("RGB",(800,220*len(rows)),"white")
        for i, rr in enumerate(rows):
            sheet.paste(rr,(0,i*220))
        sheet.save(OUT / f"phash_pairs_{start+1:03d}_{start+len(block):03d}.jpg", quality=92)

pair_sheets(near)

# Revised summary.
summary = {
    "n_rgb_images": int(len(img)),
    "n_primary_images": int(len(primary)),
    "all_readable": bool(img["readable"].all()),
    "all_640x480": bool(((img["width"]==640) & (img["height"]==480)).all()),
    "actual_tiny_files_below_20KB": int((img["size_bytes"] < 20000).sum()),
    "old_low_sharpness_flag_lt80": int((img["sharpness_energy"] < 80).sum()),
    "old_low_sharpness_flag_fraction": float((img["sharpness_energy"] < 80).mean()),
    "sharpness_percentiles": {
        "p01": float(img["sharpness_energy"].quantile(.01)),
        "p05": float(img["sharpness_energy"].quantile(.05)),
        "p50": float(img["sharpness_energy"].quantile(.50)),
        "p95": float(img["sharpness_energy"].quantile(.95)),
    },
    "exact_sha_duplicate_groups": int(
        img.groupby("sha256").size().gt(1).sum()
    ),
    "phash_cross_split_pairs_le4": int(len(near)),
    "phash_hamming_counts": {str(k): int(v) for k,v in near["phash_hamming"].value_counts().sort_index().items()},
    "exact_recipe_cross_split_groups": int(overlap["recipe_group"].nunique()) if len(overlap) else 0,
    "exact_recipe_cross_split_dishes": int(len(overlap)),
    "focused_review_candidates_union": int(len(review)),
    "decision": [
        "Do not exclude the 2980 images flagged by the original sharpness<80 rule; the rule is over-sensitive for this standardized plate imagery.",
        "Do not treat the 1516 original tiny-file flags as image-quality failures; they are the 1516 metadata dishes without overhead RGB.",
        "Automatic hard exclusions should currently be limited to unreadable/corrupt or structurally invalid files; none were found.",
        "Use exact-recipe-group-disjoint evaluation as a pre-specified sensitivity analysis.",
        "Manually review pHash candidates because the common white plate/background can create false near-duplicate matches."
    ]
}
(OUT/"stage0_3R_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
print("\nFocused review outputs:", OUT)
