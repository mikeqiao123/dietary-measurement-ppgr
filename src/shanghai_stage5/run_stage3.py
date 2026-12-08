from pathlib import Path
import numpy as np,pandas as pd,json,hashlib,platform,sklearn
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from joblib import Parallel,delayed
N=['kcal','carb_g','protein_g','fat_g']; P=['pred_'+c for c in N]; NUM=['baseline_glucose','age','bmi','hba1c_pct','sin_hour','cos_hour']; CAT=['meal','gender']; A=np.array([.01,.1,1,10,100,1000]); GRID=[(l,m) for l in [2,5,10] for m in [.5,1.]]; MODES=['M0_context','M1_reference','M2_image_raw','M3_image_ridge']; SEED=20260927

def adapt(x,y,g,z,k):
    scores=np.zeros((len(A),4))
    for t,v in GroupKFold(k).split(x,y,g):
        s=StandardScaler().fit(x[t]); xt=s.transform(x[t]); xv=s.transform(x[v])
        for j,a in enumerate(A): scores[j]+=np.sqrt(np.mean((Ridge(alpha=a).fit(xt,y[t]).predict(xv)-y[v])**2,axis=0))/k
    al=A[scores.argmin(axis=0)];s=StandardScaler().fit(x)
    return np.maximum(Ridge(alpha=al).fit(s.transform(x),y).predict(s.transform(z)),0),al.tolist()

def pair(x,y,g,t,v,k):
    u=np.empty((len(t),4));logs=[]
    for a,b in GroupKFold(k).split(x[t],y[t],g[t]):
        assert not set(g[t[a]]) & set(g[t[b]])
        u[b],al=adapt(x[t[a]],y[t[a]],g[t[a]],x[t[b]],3);logs.append(al)
    z,al=adapt(x[t],y[t],g[t],x[v],k)
    return u,z,dict(test_alpha=al,crossfit_alpha=logs)

def fold(f,t,v,d):
    g=d.patient_id.to_numpy(); y=d.iauc_positive_120.to_numpy(); raw=d[P].to_numpy();ref=d[N].to_numpy(); assert not set(g[t]) & set(g[v])
    def feats(a,b,mode,ad):
        pp=ColumnTransformer([('num','passthrough',NUM),('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),CAT)])
        xa=pp.fit_transform(d.iloc[a]);xb=pp.transform(d.iloc[b]);
        if mode==1: xa=np.c_[xa,ref[a]];xb=np.c_[xb,ref[b]]
        if mode==2: xa=np.c_[xa,raw[a]];xb=np.c_[xb,raw[b]]
        if mode==3: xa=np.c_[xa,ad[0]];xb=np.c_[xb,ad[1]]
        return xa,xb
    inner=[(t[a],t[b]) for a,b in GroupKFold(4).split(t,y[t],g[t])]
    ia=[pair(raw,ref,g,a,b,3) for a,b in inner];oa=pair(raw,ref,g,t,v,4)
    out=d.iloc[v][['occasion_key','patient_id','clinical_id','diabetes_type','iauc_positive_120']+N+P].copy();out['fold']=f;tunes=[];bestlist=[]
    for mode,name in enumerate(MODES):
        fs=[feats(a,b,mode,ad) for (a,b),ad in zip(inner,ia)]; candidates=[]
        for leaf,mf in GRID:
            sc=[]
            for (a,b),(xa,xb) in zip(inner,fs):
                rf=RandomForestRegressor(n_estimators=400,min_samples_leaf=leaf,max_features=mf,random_state=SEED+f,n_jobs=1); p=rf.fit(xa,y[a]).predict(xb);sc.append(np.sqrt(np.mean((p-y[b])**2)))
            candidates.append(dict(fold=f,model=name,min_samples_leaf=leaf,max_features=mf,mean_inner_rmse=float(np.mean(sc)),inner_rmse=json.dumps(sc)))
        best=min(candidates,key=lambda a:a['mean_inner_rmse']);tunes+=candidates;bestlist.append(best);xa,xb=feats(t,v,mode,oa)
        out[name]=RandomForestRegressor(n_estimators=400,min_samples_leaf=best['min_samples_leaf'],max_features=best['max_features'],random_state=SEED+f,n_jobs=1).fit(xa,y[t]).predict(xb)
    for j,c in enumerate(N):out['ridge_'+c]=oa[1][:,j]
    print('fold',f,'done',len(v),len(set(g[v])),flush=True)
    return out,tunes,bestlist,dict(fold=f,outer=oa[2],inner=[a[2] for a in ia])

def main():
    o=Path('results');o.mkdir(exist_ok=True);d=pd.read_csv('analysis_meals.csv').sort_values(['patient_id','occasion_key']).reset_index(drop=True);g=d.patient_id.to_numpy();y=d.iauc_positive_120.to_numpy();assert d.occasion_key.is_unique and d.groupby('patient_id').clinical_id.nunique().max()==1 and d.groupby('clinical_id').patient_id.nunique().max()==1;assert np.isfinite(d[NUM+N+P+['iauc_positive_120']]).all().all() and d[CAT].notna().all().all()
    print('n=',len(d),'patients=',len(set(g)),flush=True); rr=Parallel(n_jobs=4,verbose=5)(delayed(fold)(f,t,v,d) for f,(t,v) in enumerate(GroupKFold(5).split(d,y,g),1));oo=pd.concat([r[0] for r in rr]).sort_values(['patient_id','occasion_key']).reset_index(drop=True);assert len(oo)==len(d) and oo.occasion_key.is_unique and oo.groupby('patient_id').fold.nunique().max()==1
    oo.to_csv(o/'oof_predictions.csv',index=False);oo[['patient_id','fold']].drop_duplicates().to_csv(o/'patient_folds.csv',index=False);pd.DataFrame([t for r in rr for t in r[1]]).to_csv(o/'rf_tuning.csv',index=False);pd.DataFrame([t for r in rr for t in r[2]]).to_csv(o/'rf_selected.csv',index=False);(o/'ridge_penalties.json').write_text(json.dumps([r[3] for r in rr],indent=2));oo.groupby('fold').agg(meals=('occasion_key','size'),patients=('patient_id','nunique')).to_csv(o/'fold_summary.csv')
    y=oo.iauc_positive_120.to_numpy();ids,idx=np.unique(oo.patient_id,return_inverse=True);n=np.bincount(idx);w=np.random.default_rng(20261207).multinomial(len(ids),np.ones(len(ids))/len(ids),size=5000);den=w@n
    def b(e,rmse=True):
        v=w@np.bincount(idx,weights=e**2 if rmse else np.abs(e))/den;return np.sqrt(v) if rmse else v
    def ci(x):return np.quantile(x,[.025,.975]).tolist()
    mt=[];br={}
    for m in MODES:
        p=oo[m].to_numpy();e=p-y;br[m]=b(e);lo,hi=ci(br[m]);s,i=np.polyfit(p,y,1);mt.append(dict(model=m,rmse=np.sqrt(np.mean(e**2)),rmse_lo=lo,rmse_hi=hi,mae=np.mean(np.abs(e)),r2=r2_score(y,p),pearson=np.corrcoef(y,p)[0,1],calibration_slope=s,calibration_intercept=i))
    mt=pd.DataFrame(mt).set_index('model');mt.to_csv(o/'ppgr_metrics.csv');ct=[]
    for j,k in [(1,0),(2,0),(2,1),(3,2),(3,0),(3,1)]:
        m,r=MODES[j],MODES[k];v=mt.loc[m,'rmse']-mt.loc[r,'rmse'];lo,hi=ci(br[m]-br[r]);ct.append(dict(model=m,reference=r,delta_rmse=v,delta_rmse_lo=lo,delta_rmse_hi=hi,relative_rmse_pct=100*v/mt.loc[r,'rmse']))
    ct=pd.DataFrame(ct);ct.to_csv(o/'ppgr_contrasts.csv',index=False);nt=[]
    for c in N:
        e=oo['pred_'+c].to_numpy()-oo[c].to_numpy();f=oo['ridge_'+c].to_numpy()-oo[c].to_numpy();a=np.abs(e).mean();z=np.abs(f).mean();lo,hi=ci(b(f,False)-b(e,False));nt.append(dict(nutrient=c,raw_mae=a,ridge_mae=z,delta_mae=z-a,delta_mae_lo=lo,delta_mae_hi=hi,relative_mae_pct=100*(z-a)/a,raw_bias=e.mean(),ridge_bias=f.mean()))
    nt=pd.DataFrame(nt);nt.to_csv(o/'nutrient_metrics.csv',index=False);pd.DataFrame(br).to_csv(o/'bootstrap_rmse_draws.csv',index=False)
    (o/'run_metadata.json').write_text(json.dumps(dict(input_sha256=hashlib.sha256(Path('analysis_meals.csv').read_bytes()).hexdigest(),meals=len(oo),patients=len(ids),python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,rf_seed_base=SEED,bootstrap_seed=20261207,bootstrap_draws=5000,calibration='meal-level ridge, per-target alpha, zero clipping, fully nested RF tuning',alpha_grid=A.tolist(),nutrient_order=N,rf_grid=GRID,rf_trees=400),indent=2)); print(mt.to_string());print(ct.to_string(index=False));print(nt.to_string(index=False))
if __name__=='__main__':main()
