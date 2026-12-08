#!/usr/bin/env python3
"""Fixed group-held-out 7-feature PPGR benchmark: logged, legacy ResNet50, new CalorieK.

The 5 outer fold assignments are frozen; predictions for a held-out person use a
model trained on other persons only. This is an exploratory *fixed-hyperparameter*
comparison and is not a full recreation of the original historic PPGR model.
"""
import argparse,io,zipfile
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

COLS=['Calories','Carbs','Protein','Fat']

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--study-zip',required=True,type=Path)
 ap.add_argument('--manifest',required=True,type=Path);ap.add_argument('--pred',required=True,type=Path)
 ap.add_argument('--outdir',required=True,type=Path);a=ap.parse_args()
 with zipfile.ZipFile(a.study_zip) as z:
  names=[s for s in z.namelist() if s.replace('\\','/').endswith('image_nutrition_predictions_1378.csv')]
  assert len(names)==1
  df=pd.read_csv(io.BytesIO(z.read(names[0])))
 manifest=pd.read_csv(a.manifest)[['row_id','participant','outer_fold']]
 new=pd.read_csv(a.pred)
 assert len(df)==len(manifest)==len(new)==1378
 assert df.row_id.is_unique and manifest.row_id.is_unique and new.row_id.is_unique
 assert set(df.row_id)==set(new.row_id)==set(manifest.row_id)
 if 'outer_fold' in new: new=new.drop(columns=['outer_fold'])
 if 'participant' in new: new=new.drop(columns=['participant'])
 d=df.merge(manifest,on=['row_id','participant'],validate='1:1').merge(new,on='row_id',validate='1:1')
 assert d.participant.nunique()==45 and d.outer_fold.nunique()==5
 assert d.groupby('participant').outer_fold.nunique().eq(1).all()
 context=['Libre_baseline','meal_hour_sin','meal_hour_cos']
 inputs={
 'logged': ['Calories','Carbs','Protein','Fat'],
 'ResNet50':['image_pred_Calories','image_pred_Carbs','image_pred_Protein','image_pred_Fat'],
 'CalorieK':['pred_kcal','pred_carb_g','pred_protein_g','pred_fat_g']}
 for name,macros in inputs.items():
  allcols=macros+context+['PPGR_primary_raw']
  if not np.isfinite(d[allcols].to_numpy(dtype=float)).all():
   raise ValueError('Nonfinite feature/outcome in '+name)
 rows=[]
 for alg in ['Ridge','RandomForest']:
  for representation,macros in inputs.items():
   feats=macros+context
   for fold in sorted(d.outer_fold.unique()):
    tr=d[d.outer_fold!=fold];te=d[d.outer_fold==fold]
    if alg=='Ridge': model=make_pipeline(StandardScaler(),Ridge(alpha=10.0))
    else: model=RandomForestRegressor(n_estimators=120,min_samples_leaf=5,
                                       random_state=20261111,n_jobs=-1)
    model.fit(tr[feats].to_numpy(),tr.PPGR_primary_raw.to_numpy())
    preds=model.predict(te[feats].to_numpy())
    rows.extend({'row_id':int(rid),'participant':person,'fold':int(fold),
                 'algorithm':alg,'nutrition':representation,'y':float(y),'pred':float(z)}
                 for rid,person,y,z in zip(te.row_id,te.participant,te.PPGR_primary_raw,preds))
 out=pd.DataFrame(rows)
 # Evaluate exactly same participants/meals for all three representations.
 smry=[]
 for (alg,rep),sub in out.groupby(['algorithm','nutrition']):
  smry.append({'algorithm':alg,'nutrition':rep,'n_meals':len(sub),
     'n_participants':sub.participant.nunique(),
     'ppgr_rmse':float(np.sqrt(mean_squared_error(sub.y,sub.pred)))})
 summary=pd.DataFrame(smry).sort_values(['algorithm','nutrition'])
 a.outdir.mkdir(parents=True,exist_ok=True)
 out.to_csv(a.outdir/'ppgr_oof_all_methods.csv',index=False)
 summary.to_csv(a.outdir/'ppgr_fixed_7feature_summary.csv',index=False)
 print(summary.to_string(index=False))
 print('NOTE: fixed 7-feature PPGR study; do not compare its RMSE directly to the historic full-feature pipeline.')
if __name__=='__main__':main()
