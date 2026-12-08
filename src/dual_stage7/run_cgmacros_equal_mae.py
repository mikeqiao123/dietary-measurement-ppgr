"""Pending CGMacros extension. Run on extracted 20261113 handoff 03_INPUTS.
Refits reference RF with archived hyperparameters and records deviations from historical OOF.
New simulations use the same refitted predictor within each fold.
"""
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
N=['Calories','Carbs','Protein','Fat']; P=['image_pred_'+n for n in N]; C=['Libre_baseline','Age','BMI','A1c PDL (Lab)','meal_hour_sin','meal_hour_cos']; CAT=['meal_type_norm','Gender']; K=['participant','timestamp']; Y='PPGR_primary_raw'
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--inputs',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);args=ap.parse_args();root=args.inputs;out=args.out;out.mkdir(parents=True,exist_ok=True)
 d=pd.read_csv(root/'image_nutrition_predictions_1378.csv');f=pd.read_csv(root/'FROZEN_OUTER_FOLD_ASSIGNMENT.csv');o=pd.read_csv(root/'stage1C_paired_OOF_predictions_1378.csv');h=pd.read_csv(root/'inner_cv_selected_hyperparameters.csv')
 for t in [d,f,o]:t['timestamp']=pd.to_datetime(t.timestamp).astype(str)
 d=d.merge(f[K+['outer_fold']],on=K,validate='one_to_one').merge(o[K+['rf_context_plus_logged','observed_PPGR']],on=K,validate='one_to_one');assert len(d)==1378 and d.participant.nunique()==45 and d.groupby('participant').outer_fold.nunique().eq(1).all();assert np.allclose(d[Y],d.observed_PPGR);assert d[N+P+C+CAT+[Y]].notna().all().all()
 x=d[N].to_numpy(float);e=d[P].to_numpy(float)-x;g=d.participant.to_numpy();y=d[Y].to_numpy(float);folds=d.outer_fold.to_numpy(int);assert (x>=0).all(); rows=[]; errors=[]; base=np.zeros(len(d));actual=np.zeros(len(d));checks=[];R=20
 for fold in sorted(set(folds)):
  tr=np.flatnonzero(folds!=fold);te=np.flatnonzero(folds==fold);assert not set(g[tr])&set(g[te]);z=h[(h.outer_fold==fold)&(h.model=='rf_context_plus_logged')];assert len(z)==1;hp=json.loads(z.iloc[0].best_params_json)
  def features(ix,mac):
   a=d.iloc[ix][C+CAT].copy();a[N]=mac;return a
  model=Pipeline([('prep',ColumnTransformer([('num','passthrough',C+N),('cat',OneHotEncoder(handle_unknown='ignore'),CAT)])),('rf',RandomForestRegressor(n_estimators=400,random_state=20260927+fold,n_jobs=1,min_samples_leaf=hp['model__min_samples_leaf'],max_features=hp['model__max_features']))]);model.fit(features(tr,x[tr]),y[tr]);base[te]=model.predict(features(te,x[te]));actual[te]=model.predict(features(te,d[P].to_numpy(float)[te])); old=d.rf_context_plus_logged.to_numpy()[te]; checks.append(dict(fold=int(fold),n=len(te),old_rmse=float(np.sqrt(np.mean((old-y[te])**2))),refit_rmse=float(np.sqrt(np.mean((base[te]-y[te])**2))),max_abs_prediction_difference=float(np.max(np.abs(base[te]-old))),prediction_rmse_difference=float(np.sqrt(np.mean((base[te]-old)**2))))); print(checks[-1],flush=True)
  sd=x[tr].std(axis=0,ddof=1);sd[sd==0]=1;dist=(((x[te,None,:]-x[tr][None,:,:])/sd)**2).sum(axis=2);pool=tr[np.argsort(dist,axis=1,kind='stable')[:,:20]]
  for r in range(R):
   rng=np.random.default_rng(20261112+fold*100000+r*100);ee=e[pool[np.arange(len(te)),rng.integers(20,size=len(te))]];m=np.minimum(np.abs(ee),x[te]);rg=np.random.default_rng(20261208+fold*100+r)
   for mode,sign in [('original_sign',np.sign(ee)),('positive',1),('negative',-1),('random_sign',rg.choice([-1,1],size=m.shape))]:
    err=m*sign;v=x[te]+err;assert (v>=0).all();pp=model.predict(features(te,v));rows.append(pd.DataFrame({'index':te,'mode':mode,'rep':r,'prediction':pp}));er=pd.DataFrame(err,columns=N);er['index']=te;er['mode']=mode;er['rep']=r;errors.append(er)
  print('fold',fold,'complete',flush=True)
 pd.DataFrame(checks).to_csv(out/'reproduction_by_fold.csv',index=False);pd.DataFrame({'participant':g,'timestamp':d.timestamp,'fold':folds,'observed':y,'historical_reference':d.rf_context_plus_logged,'refit_reference':base,'refit_actual_image':actual}).to_csv(out/'reference_check_oof.csv',index=False);a=pd.concat(rows);er=pd.concat(errors);mae=er.groupby('mode')[N].agg(lambda v:np.abs(v).mean());assert np.allclose(mae.to_numpy(),mae.iloc[0].to_numpy()); assert np.allclose(np.abs(er[er['mode']=='original_sign'][N].to_numpy()),np.abs(er[er['mode']=='positive'][N].to_numpy()));a['se']=(a.prediction-y[a['index']])**2;ids,idx=np.unique(g,return_inverse=True);w=np.random.default_rng(20261207).multinomial(len(ids),np.ones(len(ids))/len(ids),size=5000);den=w@np.bincount(idx);rm={};b={}
 for mode,z in a.groupby('mode'):
  assert z.groupby('index').size().eq(R).all();s=z.groupby('index').se.mean().reindex(range(len(d))).to_numpy();assert np.isfinite(s).all();rm[mode]=np.sqrt(s.mean());b[mode]=np.sqrt(w@np.bincount(idx,weights=s)/den)
 pd.DataFrame([dict(mode=m,rmse=v,lo=np.quantile(b[m],.025),hi=np.quantile(b[m],.975)) for m,v in rm.items()]).to_csv(out/'metrics.csv',index=False);pd.DataFrame([dict(mode=m,reference=r,delta=rm[m]-rm[r],lo=np.quantile(b[m]-b[r],.025),hi=np.quantile(b[m]-b[r],.975)) for m,r in [(m,'original_sign') for m in rm if m!='original_sign']+[('positive','negative')]]).to_csv(out/'contrasts.csv',index=False);mae.to_csv(out/'equal_mae.csv');a.to_csv(out/'predictions.csv',index=False);er.to_csv(out/'errors.csv',index=False)
if __name__=='__main__':main()
