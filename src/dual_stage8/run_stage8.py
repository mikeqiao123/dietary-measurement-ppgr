from pathlib import Path
import argparse,json,zipfile,hashlib,platform
import pandas as pd,numpy as np,sklearn
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from joblib import Parallel,delayed,dump
OUT=Path(__file__).resolve().parent
N=['kcal','carb_g','protein_g','fat_g'];P=['pred_'+c for c in N];NUM=['baseline_glucose','age','bmi','hba1c_pct','sin_hour','cos_hour'];CAT=['meal','gender'];A=np.array([.01,.1,1,10,100,1000]);GRID=[(l,m) for l in [2,5,10] for m in [.5,1.]];MODES=['M0_context','M1_reference','M2_image_raw','M3_image_ridge'];SEED=20260927

def load(cg,sh):
 with zipfile.ZipFile(cg) as z:d=pd.read_csv(z.open(next(p for p in z.namelist() if p.endswith('/image_nutrition_predictions_1378.csv'))))
 with zipfile.ZipFile(sh) as z:s=pd.read_csv(z.open('Stage5/analysis_meals.csv'))
 d=d.rename(columns=dict(participant='pid',timestamp='meal_id',Calories='kcal',Carbs='carb_g',Protein='protein_g',Fat='fat_g',image_pred_Calories='pred_kcal',image_pred_Carbs='pred_carb_g',image_pred_Protein='pred_protein_g',image_pred_Fat='pred_fat_g',Libre_baseline='baseline_glucose',Age='age',BMI='bmi',**{'A1c PDL (Lab)':'hba1c_pct'},meal_hour_sin='sin_hour',meal_hour_cos='cos_hour',meal_type_norm='meal',Gender='gender',PPGR_primary_raw='y'))
 s=s.rename(columns=dict(patient_id='pid',occasion_key='meal_id',iauc_positive_120='y'))
 res={}
 for name,t,n,npid in [('CGMacros',d,1378,45),('Shanghai',s,326,42)]:
  t=t[['pid','meal_id','y']+NUM+CAT+N+P].copy();t.pid=t.pid.astype(str);t.meal_id=t.meal_id.astype(str);t.meal=t.meal.str.lower();t.gender=t.gender.map({'F':'F','M':'M','Female':'F','Male':'M'});t=t.sort_values(['pid','meal_id']).reset_index(drop=True)
  assert len(t)==n and t.pid.nunique()==npid and not t.duplicated(['pid','meal_id']).any();assert np.isfinite(t[NUM+N+P+['y']]).all().all() and t[CAT].notna().all().all();res[name]=t
 return res

def fit_cal(x,y,g,k):
 scores=np.zeros((len(A),4))
 for t,v in GroupKFold(k).split(x,y,g):
  s=StandardScaler().fit(x[t]);xt=s.transform(x[t]);xv=s.transform(x[v]);
  for j,a in enumerate(A):scores[j]+=np.sqrt(np.mean((Ridge(alpha=a).fit(xt,y[t]).predict(xv)-y[v])**2,axis=0))/k
 al=A[scores.argmin(axis=0)];s=StandardScaler().fit(x);m=Ridge(alpha=al).fit(s.transform(x),y);return s,m,al.tolist()
def apply(f,z):return np.maximum(f[1].predict(f[0].transform(z)),0)
def crossfit(x,y,g,k):
 u=np.empty_like(y);log=[]
 for t,v in GroupKFold(k).split(x,y,g):
  f=fit_cal(x[t],y[t],g[t],3);u[v]=apply(f,x[v]);log.append(f[2])
 return u,log

def feats(s,t,mode,alg,cal):
 a=s[NUM+CAT].copy();b=t[NUM+CAT].copy()
 if mode:
  u,v=(s[N].to_numpy(),t[N].to_numpy()) if mode==1 else ((s[P].to_numpy(),t[P].to_numpy()) if mode==2 else cal);a[N]=u;b[N]=v
 prep=ColumnTransformer([('num',StandardScaler() if alg=='Ridge' else 'passthrough',NUM+(N if mode else [])),('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),CAT)])
 return prep.fit_transform(a),prep.transform(b),prep

def reg(alg,p):return RandomForestRegressor(n_estimators=400,min_samples_leaf=p[0],max_features=p[1],random_state=SEED,n_jobs=1) if alg=='RF' else Ridge(alpha=p)
def score(alg,p,fs,ys):
 sc=[float(np.sqrt(np.mean((reg(alg,p).fit(a,y).predict(b)-z)**2))) for (a,b),(y,z) in zip(fs,ys)];return float(np.mean(sc)),sc

def run(src,dst,s,t,jobs):
 lab=src+'_to_'+dst;folder=OUT/lab;folder.mkdir(exist_ok=True);x=s[P].to_numpy();r=s[N].to_numpy();g=s.pid.to_numpy();y=s.y.to_numpy();target=t.drop(columns='y');splits=list(GroupKFold(5).split(x,y,g));ics=[];logs=[]
 for a,b in splits:
  u,log=crossfit(x[a],r[a],g[a],4);f=fit_cal(x[a],r[a],g[a],4);ics.append((u,apply(f,x[b])));logs.append({'crossfit':log,'validation_alpha':f[2]})
 u,log=crossfit(x,r,g,5);f=fit_cal(x,r,g,5);v=apply(f,target[P].to_numpy());final=(u,v);dump(f,folder/'nutrient_calibrator.joblib');(folder/'calibration.json').write_text(json.dumps(dict(inner=logs,final_crossfit=log,source_alpha=f[2]),indent=2))
 pred=target.copy();pred[['cal_'+c for c in N]]=v;rows=[];bestrows=[];fold=np.zeros(len(s),int)
 for j,(_,b) in enumerate(splits,1):fold[b]=j
 s[['pid','meal_id']].assign(source_cv_fold=fold).to_csv(folder/'source_folds.csv',index=False)
 for alg,grid in [('RF',GRID),('Ridge',[.1,1,10,100])]:
  for i,m in enumerate(MODES):
   fs=[feats(s.iloc[a],s.iloc[b],i,alg,ad)[:2] for (a,b),ad in zip(splits,ics)];ys=[(y[a],y[b]) for a,b in splits];sc=Parallel(n_jobs=jobs)(delayed(score)(alg,p,fs,ys) for p in grid);j=min(range(len(grid)),key=lambda j:sc[j][0]);p=grid[j]
   rows += [dict(algorithm=alg,mode=m,param=json.dumps(q),cv_rmse=k[0],fold_rmse=json.dumps(k[1])) for q,k in zip(grid,sc)];bestrows.append(dict(algorithm=alg,mode=m,param=json.dumps(p),cv_rmse=sc[j][0]));a,b,prep=feats(s,target,i,alg,final);model=reg(alg,p).fit(a,y);name=alg+'_'+m;pred[name]=model.predict(b);dump((prep,model),folder/(name+'.joblib'),compress=3);print(lab,name,p,round(sc[j][0],2),flush=True)
 pred['y']=t.y;pred['source_mean_prediction']=y.mean();pred.to_csv(folder/'predictions.csv',index=False);pd.DataFrame(rows).to_csv(folder/'tuning.csv',index=False);pd.DataFrame(bestrows).to_csv(folder/'selected.csv',index=False);return pred

def evaluate(lab,p,s):
 rows=[];ct=[];nt=[];support=[]
 for c in NUM+N+P:
  lo,hi=s[c].min(),s[c].max();f=(p[c]<lo)|(p[c]>hi);support.append(dict(direction=lab,feature=c,source_min=lo,source_max=hi,target_outside=int(f.sum()),target_pct=100*f.mean()))
 inrange=~((p[NUM]<s[NUM].min())|(p[NUM]>s[NUM].max())).any(axis=1)
 for subset,mask in [('all',np.ones(len(p),bool)),('main_meals',p.meal.isin(['breakfast','lunch','dinner'])),('context_range',inrange)]:
  z=p.loc[mask].reset_index(drop=True);y=z.y.to_numpy();ids,ix=np.unique(z.pid,return_inverse=True)
  if not len(ids):continue
  n=np.bincount(ix);w=np.random.default_rng(20261207).multinomial(len(ids),np.ones(len(ids))/len(ids),size=5000);den=w@n
  def bs(e,rm=True):
   val=w@np.bincount(ix,weights=e**2 if rm else abs(e))/den;return np.sqrt(val) if rm else val
  def ci(x):return np.quantile(x,[.025,.975])
  rr={};dd={}
  for alg in ['RF','Ridge','Mean']:
   names=[alg+'_'+m for m in MODES] if alg!='Mean' else ['source_mean_prediction']
   for name in names:
    q=z[name].to_numpy();e=q-y;rm=np.sqrt(np.mean(e**2));rr[name]=rm;dd[name]=bs(e);lo,hi=ci(dd[name]);sl,it=np.polyfit(q,y,1) if np.std(q)>1e-8 and len(y)>1 else (np.nan,np.nan);rows.append(dict(direction=lab,subset=subset,algorithm=alg,model=name,n_meals=len(z),n_patients=len(ids),rmse=rm,lo=lo,hi=hi,mae=abs(e).mean(),r2=r2_score(y,q) if len(y)>1 else np.nan,mean_error=e.mean(),calibration_slope=sl,calibration_intercept=it))
   if alg!='Mean':
    for j,k in [(1,0),(2,0),(2,1),(3,2),(3,0),(3,1)]:
     a,b=names[j],names[k];lo,hi=ci(dd[a]-dd[b]);ct.append(dict(direction=lab,subset=subset,algorithm=alg,model=MODES[j],reference=MODES[k],n_meals=len(z),n_patients=len(ids),delta_rmse=rr[a]-rr[b],lo=lo,hi=hi,relative_pct=100*(rr[a]-rr[b])/rr[b]))
  for c in N:
   e=z['pred_'+c].to_numpy()-z[c].to_numpy();f=z['cal_'+c].to_numpy()-z[c].to_numpy();a=abs(e).mean();b=abs(f).mean();lo,hi=ci(bs(f,False)-bs(e,False));nt.append(dict(direction=lab,subset=subset,nutrient=c,n_meals=len(z),n_patients=len(ids),raw_mae=a,cal_mae=b,delta_mae=b-a,lo=lo,hi=hi,relative_pct=100*(b-a)/a,raw_bias=e.mean(),cal_bias=f.mean()))
 return rows,ct,nt,support

def main():
 a=argparse.ArgumentParser();a.add_argument('--cg',type=Path,required=True);a.add_argument('--sh',type=Path,required=True);a.add_argument('--jobs',type=int,default=4);a=a.parse_args();ds=load(a.cg,a.sh);outs=[[],[],[],[]]
 for name,d in ds.items():d.to_csv(OUT/(name+'_harmonized.csv'),index=False)
 for src,dst in [('CGMacros','Shanghai'),('Shanghai','CGMacros')]:
  s,t=ds[src],ds[dst];p=run(src,dst,s,t,a.jobs)
  for l,o in zip(outs,evaluate(src+'_to_'+dst,p,s)):l.extend(o)
  for name,o in zip(['external_metrics','external_contrasts','external_nutrient_metrics','range_support'],outs):pd.DataFrame(o).to_csv(OUT/(name+'.csv'),index=False)
 (OUT/'metadata.json').write_text(json.dumps(dict(input_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [a.cg,a.sh]},python=platform.python_version(),sklearn=sklearn.__version__,seed=SEED,bootstrap=5000,source_cv='five grouped folds, calibration nested inside source folds, crossfit source training, full-source frozen target application',rf_grid=GRID,rf_trees=400,ridge_grid=[.1,1,10,100],nutrient_alpha=A.tolist()),indent=2))
if __name__=='__main__':main()
