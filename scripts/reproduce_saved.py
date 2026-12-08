"""Recalculate metrics from retained predictions; never refit or edit source inputs."""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd

def rmse(y,p):return float(np.sqrt(np.mean((np.asarray(y)-np.asarray(p))**2)))
def main():
 a=argparse.ArgumentParser();a.add_argument('--author-data',type=Path,required=True);a.add_argument('--out',type=Path,default=Path('outputs/saved_reproduction'));a=a.parse_args();root=a.author_data.resolve();a.out.mkdir(parents=True,exist_ok=True);rows=[];checks=[]
 def check(name,value,expected,tol=.0051):
  ok=bool(abs(value-expected)<=tol);checks.append(dict(check=name,value=value,expected=expected,tolerance=tol,passed=ok))
 d=pd.read_csv(root/'cgmacros_ac400/stage1c_original_oof_predictions.csv');g=d.groupby('participant').outer_fold.nunique();assert len(d)==1378 and g.size==45 and g.eq(1).all();assert d.groupby('outer_fold').size().to_dict()=={1:262,2:280,3:279,4:280,5:277}
 for col,target in [('rf_context',2593.39),('rf_context_plus_logged',2389.24),('rf_context_plus_image',2541.19)]:
  v=rmse(d.observed_PPGR,d[col]);rows.append(dict(protocol='CGMacros_primary',condition=col,n=len(d),rmse=v));check(col,v,target)
 for label,folder,col,target in [('recalibration','CGMacros_Stage3A2_StrictNested_Recalibration','rf_context_plus_calibrated_image_strict_nested',2563.32),('probe','CGMacros_Stage3B_FrozenBackbone_LinearProbe','rf_context_plus_probe',2502.48)]:
  p=root/'retained_analysis'/folder/'paired_PPGR_OOF_predictions.csv';q=pd.read_csv(p)
  if col not in q:raise ValueError(f'Expected {col}; got {q.columns.tolist()}')
  v=rmse(q.observed_PPGR,q[col]);rows.append(dict(protocol='CGMacros_adaptation',condition=label,n=len(q),rmse=v));check(label,v,target)
 q=pd.read_csv(root/'shanghai_stage3/results/oof_predictions.csv');assert len(q)==326 and q.patient_id.nunique()==42 and q.groupby('patient_id').fold.nunique().eq(1).all()
 for col in ['M0_context','M1_reference','M2_image_raw','M3_image_ridge']:rows.append(dict(protocol='Shanghai_held_out',condition=col,n=len(q),rmse=rmse(q.iauc_positive_120,q[col])))
 ref=pd.read_csv(root/'dual_stage7/results/reference_check_oof.csv');sim=pd.read_csv(root/'dual_stage7/results/predictions.csv');expected=pd.read_csv(root/'dual_stage7/results/metrics.csv').set_index('mode');errors=pd.read_csv(root/'dual_stage7/results/errors.csv');nut=['Calories','Carbs','Protein','Fat'];ma=errors.groupby('mode')[nut].agg(lambda x:np.abs(x).mean());assert np.allclose(ma,ma.iloc[0]);checks.append(dict(check='equal_absolute_nutrient_errors_across_signs',passed=True))
 for mode,x in sim.groupby('mode'):
  assert x['index'].between(0,len(ref)-1).all() and x.groupby('index').size().eq(20).all();y=ref.observed.to_numpy()[x['index'].to_numpy(int)];v=rmse(y,x.prediction);assert np.allclose((y-x.prediction)**2,x.se);check('sign_'+mode,v,float(expected.loc[mode,'rmse']),1e-7);rows.append(dict(protocol='CGMacros_historical_refit_sign',condition=mode,n=len(ref),rmse=v))
 exp=pd.read_csv(root/'dual_stage8/external_metrics.csv')
 for direction in ['CGMacros_to_Shanghai','Shanghai_to_CGMacros']:
  t=pd.read_csv(root/'dual_stage8'/direction/'predictions.csv')
  for col in [c for c in t if c.startswith(('RF_M','Ridge_M'))]:
   v=rmse(t.y,t[col]);e=exp[(exp.direction==direction)&(exp.subset=='all')&(exp.model==col)];assert len(e)==1;check(direction+'_'+col,v,float(e.iloc[0].rmse),1e-7);rows.append(dict(protocol=direction,condition=col,n=len(t),rmse=v))
 pd.DataFrame(rows).to_csv(a.out/'recalculated_metrics.csv',index=False);(a.out/'checks.json').write_text(json.dumps(checks,indent=2));failed=[c for c in checks if not c['passed']];print(json.dumps(dict(checks=len(checks),failed=len(failed),output=str(a.out)),indent=2));assert not failed,failed
if __name__=='__main__':main()
