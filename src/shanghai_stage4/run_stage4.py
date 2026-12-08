from pathlib import Path
import sys,json,hashlib
import numpy as np,pandas as pd,sklearn,xgboost
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score
from xgboost import XGBRegressor
from run_stage3 import N,P,NUM,CAT,pair,SEED
from joblib import Parallel,delayed
O=Path('results');O.mkdir(exist_ok=True)
MED={'sc':['Insulin dose - s.c.'],'bolus':['CSII - bolus insulin (Novolin R, IU)'],'basal':['CSII - basal insulin (Novolin R, IU / H)','胰岛素泵基础量 (Novolin R, IU / H)'],'iv':['Insulin dose - i.v.'],'noninsulin':['Non-insulin hypoglycemic agents']}
ADDED=['prior_'+k for k in MED];MODES=['M0','M1','M2','M3']; ALPHAS=[.01,.1,1,10,100,1000]; XGRID=[(dep,n,lr) for dep in [1,2,3] for n,lr in [(100,.05),(200,.025)]]
def meds(d,c):
 c=c.copy();c['dt']=pd.to_datetime(c.Date,errors='coerce',format='mixed');c=c[c.source.isin(d.source)].copy()
 for key,cols in MED.items():
  v=c[cols];c[key]=v.apply(lambda s:s.notna() & ~s.astype(str).str.strip().str.lower().isin(['','0','0.0','nan','none','-','no']),axis=0).any(axis=1)
 z=[]
 for r in d.itertuples():
  t=pd.Timestamp(r.time);f=c[c.source.eq(r.source)];p=f[(f.dt>=t-pd.Timedelta(hours=2))&(f.dt<t)];same=f[f.dt.eq(t)];after=f[(f.dt>t)&(f.dt<=t+pd.Timedelta(hours=2))];q={'occasion_key':r.occasion_key}
  for label,a in [('prior',p),('at_meal',same),('post',after)]:
   for k in MED:q[label+'_'+k]=int(a[k].any())
  q['pre_window_observed_min']=(t-f.dt.min()).total_seconds()/60;z.append(q)
 z=pd.DataFrame(z);z.to_csv(O/'medication_event_flags.csv',index=False);return d.merge(z,on='occasion_key',validate='one_to_one')
def estimator(alg,h,seed):
 if alg=='Ridge':return Ridge(alpha=h)
 dep,n,lr=h;return XGBRegressor(max_depth=dep,n_estimators=n,learning_rate=lr,min_child_weight=5,reg_lambda=5,n_jobs=1,random_state=seed,verbosity=0)
def fold(f,d):
 g=d.patient_id.to_numpy();y=d.iauc_positive_120.to_numpy();raw=d[P].to_numpy();ref=d[N].to_numpy();t=np.flatnonzero(d.fold.ne(f));v=np.flatnonzero(d.fold.eq(f));assert not set(g[t])&set(g[v]);inner=[(t[a],t[b]) for a,b in GroupKFold(4).split(t,y[t],g[t])];ia=[pair(raw,ref,g,a,b,3) for a,b in inner];oa=pair(raw,ref,g,t,v,4)
 def features(a,b,ctx,mode,ad):
  num=NUM+(ADDED if ctx in ['clinical','clinical_at'] else [])+(['at_meal_'+k for k in MED] if ctx=='clinical_at' else []);cat=CAT+(['diabetes_type'] if ctx!='base' else []);pp=ColumnTransformer([('num','passthrough',num),('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),cat)]);xa=pp.fit_transform(d.iloc[a]);xb=pp.transform(d.iloc[b]);
  if mode=='M1':xa=np.c_[xa,ref[a]];xb=np.c_[xb,ref[b]]
  elif mode=='M2':xa=np.c_[xa,raw[a]];xb=np.c_[xb,raw[b]]
  elif mode=='M3':xa=np.c_[xa,ad[0]];xb=np.c_[xb,ad[1]]
  elif mode in N:j=N.index(mode);xa=np.c_[xa,ref[a,j]];xb=np.c_[xb,ref[b,j]]
  return xa,xb
 out=d.iloc[v][['occasion_key','patient_id','fold','diabetes_type','iauc_positive_120']].copy();tune=[]
 for ctx in ['base','type','clinical','clinical_at']:
  for mode in (MODES+N if ctx in ['base','clinical'] else MODES if ctx=='clinical_at' else ['M0','M1']):
   fs=[features(a,b,ctx,mode,ad) for (a,b),ad in zip(inner,ia)];outer=features(t,v,ctx,mode,oa)
   for alg in (['Ridge','XGB'] if mode in MODES else ['Ridge']):
    key=f'{alg}_{ctx}_{mode}';scores=[];grid=ALPHAS if alg=='Ridge' else XGRID
    def prep(xa,xb):
     if alg=='Ridge':s=StandardScaler().fit(xa);return s.transform(xa),s.transform(xb)
     return xa,xb
    fs2=[prep(xa,xb) for xa,xb in fs]
    for h in grid:
     rms=[np.sqrt(np.mean((estimator(alg,h,SEED+f).fit(xa,y[a]).predict(xb)-y[b])**2)) for (a,b),(xa,xb) in zip(inner,fs2)];scores.append(float(np.mean(rms)));tune.append(dict(fold=f,model=key,params=json.dumps(h),mean_inner_rmse=scores[-1]))
    best=grid[int(np.argmin(scores))];xa,xb=prep(*outer);out[key]=estimator(alg,best,SEED+f).fit(xa,y[t]).predict(xb)
    for row in tune[-len(grid):]:row['selected']=row['params']==json.dumps(best)
 print('fold',f,'complete',flush=True);return out,tune

def main():
 d=pd.read_csv('analysis_meals.csv').sort_values(['patient_id','occasion_key']).reset_index(drop=True);d=d.merge(pd.read_csv('patient_folds.csv'),on='patient_id',validate='many_to_one');d=meds(d,pd.read_pickle(sys.argv[1]));assert len(d)==326 and d.patient_id.nunique()==42 and d.occasion_key.is_unique;d.to_csv(O/'analysis_with_medication_flags.csv',index=False)
 rr=Parallel(n_jobs=4)(delayed(fold)(f,d) for f in range(1,6));oo=pd.concat([r[0] for r in rr]).sort_values(['patient_id','occasion_key']).reset_index(drop=True);pd.DataFrame([t for r in rr for t in r[1]]).to_csv(O/'tuning.csv',index=False);rf=pd.read_csv('oof_predictions.csv');oo=oo.merge(rf[['occasion_key','M0_context','M1_reference','M2_image_raw','M3_image_ridge']].rename(columns=dict(zip(['M0_context','M1_reference','M2_image_raw','M3_image_ridge'],['RF_base_'+m for m in MODES]))),on='occasion_key',validate='one_to_one');oo.to_csv(O/'oof_predictions_stage4.csv',index=False)
 y=oo.iauc_positive_120.to_numpy();ids,idx=np.unique(oo.patient_id,return_inverse=True);n=np.bincount(idx);w=np.random.default_rng(20261207).multinomial(len(ids),np.ones(len(ids))/len(ids),size=5000);den=w@n;models=oo.columns[5:];b={};rows=[]
 for m in models:
  e=oo[m].to_numpy()-y;b[m]=np.sqrt((w@np.bincount(idx,weights=e**2))/den);lo,hi=np.quantile(b[m],[.025,.975]);rows.append(dict(model=m,rmse=np.sqrt(np.mean(e**2)),mae=np.mean(np.abs(e)),r2=r2_score(y,oo[m]),rmse_lo=lo,rmse_hi=hi))
 mt=pd.DataFrame(rows).set_index('model');mt.to_csv(O/'metrics.csv');ct=[]
 def compare(m,r):
  if m not in b or r not in b:return
  delta=mt.loc[m,'rmse']-mt.loc[r,'rmse'];lo,hi=np.quantile(b[m]-b[r],[.025,.975]);ct.append(dict(model=m,reference=r,delta_rmse=delta,lo=lo,hi=hi,relative_pct=100*delta/mt.loc[r,'rmse']))
 for alg in ['RF','Ridge','XGB']:
  for ctx in ['base','type','clinical','clinical_at']:
   k=f'{alg}_{ctx}_';
   for m,r in [('M1','M0'),('M2','M0'),('M3','M2'),('M3','M0'),('M2','M1')]+[(n,'M0') for n in N]:compare(k+m,k+r)
  for ctx in ['type','clinical','clinical_at']:
   for m in MODES:compare(f'{alg}_{ctx}_{m}',f'{alg}_base_{m}')
  for m in ['M0','M1']:compare(f'{alg}_clinical_{m}',f'{alg}_type_{m}')
  for m in MODES:compare(f'{alg}_clinical_at_{m}',f'{alg}_clinical_{m}')
 pd.DataFrame(ct).to_csv(O/'contrasts.csv',index=False);
 clips=[]
 for alg in ['RF','Ridge','XGB']:
  for ctx in ['base','clinical','clinical_at']:
   k=f'{alg}_{ctx}_'
   if k+'M3' not in oo:continue
   e0=np.maximum(oo[k+'M0'].to_numpy(),0)-y;e1=np.maximum(oo[k+'M1'].to_numpy(),0)-y;e2=np.maximum(oo[k+'M2'].to_numpy(),0)-y;e3=np.maximum(oo[k+'M3'].to_numpy(),0)-y
   for m,r,e,f in [('M1','M0',e1,e0),('M3','M2',e3,e2)]:
    eb=np.sqrt((w@np.bincount(idx,weights=e**2))/den);fb=np.sqrt((w@np.bincount(idx,weights=f**2))/den);lo,hi=np.quantile(eb-fb,[.025,.975]);clips.append(dict(model=k+m,reference=k+r,delta_rmse=np.sqrt(np.mean(e**2))-np.sqrt(np.mean(f**2)),lo=lo,hi=hi,n_negative_model=int((oo[k+m]<0).sum()),n_negative_reference=int((oo[k+r]<0).sum())))
 pd.DataFrame(clips).to_csv(O/'nonnegative_sensitivity.csv',index=False);pd.DataFrame(b).to_csv(O/'bootstrap_draws.csv',index=False)
 sub=[]
 for typ,u in oo.groupby('diabetes_type'):
  for m in models:sub.append(dict(diabetes_type=typ,model=m,meals=len(u),patients=u.patient_id.nunique(),rmse=np.sqrt(np.mean((u[m]-u.iauc_positive_120)**2))))
 pd.DataFrame(sub).to_csv(O/'subgroup_descriptive.csv',index=False)
 desc=[]
 for typ,u in [('all',d)]+list(d.groupby('diabetes_type')):
  r=dict(diabetes_type=typ,meals=len(u),patients=u.patient_id.nunique());r.update({c:int(u[c].sum()) for c in d if c.startswith(('prior_','at_meal_','post_'))});r.update({n+'_sd':float(u[n].std()) for n in N});desc.append(r)
 pd.DataFrame(desc).to_csv(O/'clinical_descriptive.csv',index=False)
 (O/'metadata.json').write_text(json.dumps(dict(input_sha256=hashlib.sha256(Path('analysis_meals.csv').read_bytes()).hexdigest(),fold_sha256=hashlib.sha256(Path('patient_folds.csv').read_bytes()).hexdigest(),clinical_pickle_sha256=hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest(),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,xgboost=xgboost.__version__,ridge_grid=ALPHAS,xgb_grid=XGRID,bootstrap_seed=20261207,bootstrap_draws=5000),indent=2));print(mt.round(2).to_string());print(pd.DataFrame(ct).round(2).to_string(index=False));print(pd.DataFrame(desc).to_string(index=False))
if __name__=='__main__':main()
