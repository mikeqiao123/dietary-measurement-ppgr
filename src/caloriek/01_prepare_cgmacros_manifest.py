#!/usr/bin/env python3
"""Generate a row-locked image manifest for the frozen CGMacros cohort.

No model training and no nutrition/PPGR validation occurs here.
Original files are read-only; each row keeps its historic row_id and outer_fold.
"""
import argparse, io, json, zipfile
from pathlib import Path
import pandas as pd


def read_member(z, suffix):
    hits = [n for n in z.namelist() if n.replace('\\','/').endswith(suffix)]
    if len(hits) != 1:
        raise RuntimeError(f'Expected one ZIP member ending {suffix!r}; found {hits}')
    return pd.read_csv(io.BytesIO(z.read(hits[0])))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--study-zip', required=True, type=Path)
    p.add_argument('--photos-root', required=True, type=Path,
                   help=r'Original folder containing CGMacros-001/photos/, etc')
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--allow-missing', action='store_true',
                   help='Produce a manifest even if source photos are unavailable (for audit only).')
    a = p.parse_args()
    with zipfile.ZipFile(a.study_zip) as z:
        df = read_member(z, 'image_nutrition_predictions_1378.csv')
        folds = read_member(z, 'FROZEN_OUTER_FOLD_ASSIGNMENT.csv')
    assert len(df) == 1378 and df.participant.nunique() == 45, 'Unexpected frozen cohort'
    assert df.row_id.is_unique, 'Duplicate frozen row IDs'
    assert folds[['participant', 'timestamp']].drop_duplicates().shape[0] == len(folds)
    df = df.merge(folds, on=['participant','timestamp'], how='left', validate='1:1')
    assert df.outer_fold.notna().all(), 'Missing frozen fold assignment'
    assert df.groupby('participant').outer_fold.nunique().eq(1).all(), 'Participant leaks across folds'
    rows=[]
    for r in df.itertuples(index=False):
        rel = str(r.image_path_raw).replace('\\','/')
        if rel.startswith('/') or '..' in Path(rel).parts:
            raise ValueError(f'Invalid relative photo path: {rel}')
        path=a.photos_root / r.participant / Path(rel)
        rows.append({'row_id':r.row_id,'participant':r.participant,'timestamp':r.timestamp,
            'outer_fold':int(r.outer_fold),'image_rel':f'{r.participant}/{rel}',
            'image_abs':str(path),'photo_exists':path.is_file(),
            'logged_kcal':float(r.Calories),'logged_carb_g':float(r.Carbs),
            'logged_protein_g':float(r.Protein),'logged_fat_g':float(r.Fat),
            'resnet50_kcal':float(r.image_pred_Calories),
            'resnet50_carb_g':float(r.image_pred_Carbs),
            'resnet50_protein_g':float(r.image_pred_Protein),
            'resnet50_fat_g':float(r.image_pred_Fat)})
    result=pd.DataFrame(rows).sort_values('row_id')
    a.out.parent.mkdir(parents=True,exist_ok=True)
    result.to_csv(a.out,index=False,encoding='utf-8-sig')
    summary={'n_meals':len(result),'n_people':result.participant.nunique(),
        'n_photos_found':int(result.photo_exists.sum()),
        'n_photos_missing':int((~result.photo_exists).sum()),
        'n_folds':result.outer_fold.nunique(),
        'photos_root':str(a.photos_root), 'ready_for_inference':bool(result.photo_exists.all())}
    a.out.with_suffix('.audit.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(summary,indent=2,ensure_ascii=False))
    if not summary['ready_for_inference'] and not a.allow_missing:
        raise SystemExit('Missing original photos: manifest saved, inference blocked. Check --photos-root.')

if __name__=='__main__':main()
