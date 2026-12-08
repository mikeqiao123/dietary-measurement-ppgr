#!/usr/bin/env python3
"""Paired nutrient-estimation metrics for previously frozen CGMacros meals.

Outputs are a diagnostic gate only: no PPGR assessment, no image model hyperparameter selection.
"""
import argparse
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import spearmanr

def main():
 p=argparse.ArgumentParser();p.add_argument('--manifest',required=True,type=Path)
 p.add_argument('--pred',required=True,type=Path);p.add_argument('--out',required=True,type=Path)
 a=p.parse_args()
 m=pd.read_csv(a.manifest);z=pd.read_csv(a.pred)
 assert m.row_id.is_unique and z.row_id.is_unique
 assert set(m.row_id)==set(z.row_id), 'New model predictions do not match all 1,378 frozen rows'
 d=m.merge(z,on=['row_id','participant','outer_fold'],how='inner',validate='1:1')
 assert len(d)==1378 and d.participant.nunique()==45
 result=[]
 for kind in ['kcal','carb_g','protein_g','fat_g']:
  truth=d[f'logged_{kind}'].to_numpy()
  for label,col in [('ResNet50',f'resnet50_{kind}'),('CalorieK',f'pred_{kind}')]:
   values=d[col].to_numpy()
   assert np.isfinite(values).all() and np.isfinite(truth).all()
   err=values-truth
   rho=spearmanr(values,truth).statistic
   result.append({'nutrient':kind,'model':label,'n_meals':len(d),
       'n_people':d.participant.nunique(),'RMSE':float(np.sqrt(np.mean(err**2))),
       'MAE':float(np.mean(abs(err))),'bias':float(np.mean(err)),
       'Spearman':float(rho)})
 out=pd.DataFrame(result)
 a.out.parent.mkdir(parents=True,exist_ok=True)
 out.to_csv(a.out,index=False,encoding='utf-8-sig')
 print(out.to_string(index=False))
 print('WARNING: Food-record nutrients are references, not objective ground truth.')
 print('WARNING: Nutrition RMSE alone cannot demonstrate downstream PPGR gain.')
if __name__=='__main__':main()
