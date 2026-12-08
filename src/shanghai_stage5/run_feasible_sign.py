from pathlib import Path
import pandas as pd,numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from run_stage3 import N,NUM,CAT,SEED
p=Path('results');k='occasion_key';d=pd.read_csv('analysis_meals.csv').merge(pd.read_csv('patient_folds.csv'),on='patient_id').sort_values(['patient_id',k]).reset_index(drop=True);s=pd.read_csv('rf_selected.csv');e=pd.read_csv(p/'simulation_errors.csv');e=e[e['mode']=='conditional_joint'];rows=[];errs=[]
for f in sorted(d.fold.unique()):
 tr=d[d.fold!=f];te=d[d.fold==f].set_index(k);pp=ColumnTransformer([('num','passthrough',NUM),('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),CAT)]);c=pp.fit_transform(tr);v=pp.transform(te);h=s[(s.fold==f)&(s.model=='M1_reference')].iloc[0];rf=RandomForestRegressor(n_estimators=400,min_samples_leaf=int(h.min_samples_leaf),max_features=float(h.max_features),random_state=SEED+f,n_jobs=1).fit(np.c_[c,tr[N]],tr.iauc_positive_120);x=te[N].to_numpy()
 for r in range(20):
  a=e[(e.fold==f)&(e.rep==r)].set_index(k).reindex(te.index)[N].to_numpy(); assert np.isfinite(a).all();m=np.minimum(np.abs(a),x); assert (m>=0).all(); rng=np.random.default_rng(20261208+f*100+r)
  for name,sign in [('original_sign',np.sign(a)),('positive',1),('negative',-1),('random_sign',rng.choice([-1,1],size=a.shape))]:
   z=x+m*sign;assert (z>=0).all(); y=rf.predict(np.c_[v,z]);rows.append(pd.DataFrame({k:te.index,'mode':name,'rep':r,'prediction':y}));ee=pd.DataFrame(m*sign,columns=N);ee[k]=te.index;ee['mode']=name;ee['rep']=r;errs.append(ee)
a=pd.concat(rows);a.to_csv(p/'feasible_sign_predictions.csv',index=False);er=pd.concat(errs);er.to_csv(p/'feasible_sign_errors.csv',index=False);mt=er.groupby('mode')[N].agg(lambda x:np.abs(x).mean());assert np.allclose(mt.to_numpy(),mt.iloc[0].to_numpy());mt.to_csv(p/'feasible_sign_mae.csv');a=a.merge(d[[k,'iauc_positive_120']],on=k);a['se']=(a.prediction-a.iauc_positive_120)**2;ids,idx=np.unique(d.patient_id,return_inverse=True);w=np.random.default_rng(20261207).multinomial(len(ids),np.ones(len(ids))/len(ids),size=5000);den=w@np.bincount(idx);b={};rm={}
for n,g in a.groupby('mode'):
 z=g.groupby(k).se.mean().reindex(d[k]).to_numpy();rm[n]=np.sqrt(z.mean());b[n]=np.sqrt(w@np.bincount(idx,weights=z)/den)
res=pd.DataFrame([dict(mode=n,rmse=v,lo=np.quantile(b[n],.025),hi=np.quantile(b[n],.975)) for n,v in rm.items()]);res.to_csv(p/'feasible_sign_metrics.csv',index=False);pairs=[(n,'original_sign') for n in rm if n!='original_sign']+[('positive','negative')];ct=pd.DataFrame([dict(mode=n,reference=r,delta=rm[n]-rm[r],lo=np.quantile(b[n]-b[r],.025),hi=np.quantile(b[n]-b[r],.975)) for n,r in pairs]);ct.to_csv(p/'feasible_sign_contrasts.csv',index=False);print(res);print(ct);print(mt)
