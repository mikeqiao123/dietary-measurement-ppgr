from pathlib import Path
import numpy as np,pandas as pd,json,hashlib,platform,sklearn
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from joblib import Parallel,delayed
from run_stage3 import N,P,NUM,CAT,SEED
R=20; BASE=20261112

def fold(f,d,sel):
    tr=np.flatnonzero(d.fold!=f);te=np.flatnonzero(d.fold==f);g=d.patient_id.to_numpy();y=d.iauc_positive_120.to_numpy();x=d[N].to_numpy();raw=d[P].to_numpy();e=raw-x
    assert not set(g[tr])&set(g[te])
    pp=ColumnTransformer([('num','passthrough',NUM),('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),CAT)])
    c=pp.fit_transform(d.iloc[tr]);v=pp.transform(d.iloc[te]); sd=x[tr].std(axis=0,ddof=1);sd[sd==0]=1
    def pools(ix,k=20,dim=None):
        dist=((x[ix,None,:]-x[tr][None,:,:])/sd)**2
        dist=dist.sum(axis=2) if dim is None else dist[:,:,dim];dist[g[ix,None]==g[tr][None,:]]=np.inf
        assert np.isfinite(dist).sum(axis=1).min()>=k
        return tr[np.argsort(dist,axis=1,kind='stable')[:,:k]]
    pooltr=pools(tr);pt={k:pools(te,k) for k in [10,20,50]}; pi=[pools(te,20,j) for j in range(4)]
    def rf(mode,seed):
        p=sel[(sel.fold==f)&(sel.model==mode)].iloc[0];return RandomForestRegressor(n_estimators=400,min_samples_leaf=int(p.min_samples_leaf),max_features=float(p.max_features),random_state=seed,n_jobs=1)
    fr=rf('M1_reference',SEED+f).fit(np.c_[c,x[tr]],y[tr]); static=pd.DataFrame({'occasion_key':d.occasion_key.iloc[te].to_numpy(),'fold':f,'frozen_ref':fr.predict(np.c_[v,x[te]]),'frozen_raw':fr.predict(np.c_[v,raw[te]]),'frozen_calibrated':fr.predict(np.c_[v,d[['ridge_'+n for n in N]].to_numpy()[te]])})
    assert np.allclose(static.frozen_ref,d.M1_reference.iloc[te],atol=1e-8)
    rows=[]; errors=[]
    for r in range(R):
        rng=np.random.default_rng(BASE+f*100000+r*100)
        def draw(p): return p[np.arange(len(p)),rng.integers(p.shape[1],size=len(p))]
        etr=e[draw(pooltr)]; ee=e[draw(pt[20])]; abs_e=np.abs(ee)
        cases={'conditional_joint':ee,'unconditional_joint':e[rng.choice(tr,len(te))],'conditional_independent':np.column_stack([e[draw(pi[j]),j] for j in range(4)]),'centered_joint':ee-e[tr].mean(axis=0),'k10':e[draw(pt[10])],'k50':e[draw(pt[50])],'same_mae_random_sign':abs_e*rng.choice([-1,1],size=ee.shape),'same_mae_positive':abs_e,'same_mae_negative':-abs_e}
        for name,err in cases.items():
            z=x[te]+err;pred=fr.predict(np.c_[v,z]);rows.append(pd.DataFrame({'occasion_key':d.occasion_key.iloc[te].to_numpy(),'fold':f,'rep':r,'mode':'frozen_'+name,'prediction':pred})); ed=pd.DataFrame(err,columns=N);ed['occasion_key']=d.occasion_key.iloc[te].to_numpy();ed['fold']=f;ed['rep']=r;ed['mode']=name;errors.append(ed)
        rows.append(pd.DataFrame({'occasion_key':d.occasion_key.iloc[te].to_numpy(),'fold':f,'rep':r,'mode':'frozen_conditional_joint_clipped','prediction':fr.predict(np.c_[v,np.maximum(x[te]+ee,0)])}))
        rr=rf('M2_image_raw',BASE+r*100+f).fit(np.c_[c,x[tr]+etr],y[tr]);rows.append(pd.DataFrame({'occasion_key':d.occasion_key.iloc[te].to_numpy(),'fold':f,'rep':r,'mode':'retrained_conditional_joint','prediction':rr.predict(np.c_[v,x[te]+ee])}))
    rg=np.random.default_rng(BASE+f*100000+9000); draws=e[pt[20][np.arange(len(te))[:,None],rg.integers(20,size=(len(te),100))]]; lo,hi=np.quantile(draws,[.05,.95],axis=1); dist=np.sqrt((((x[te,None,:]-x[pt[20]])/sd)**2).sum(axis=2).mean(axis=1)); cov=pd.DataFrame({'occasion_key':d.occasion_key.iloc[te].to_numpy(),'fold':f,'support_distance':dist})
    for j,n in enumerate(N):cov[n+'_covered']=(e[te,j]>=lo[:,j])&(e[te,j]<=hi[:,j]);cov[n+'_lo']=lo[:,j];cov[n+'_hi']=hi[:,j]
    print('fold',f,'complete',flush=True);return static,pd.concat(rows),pd.concat(errors),cov

def main():
    o=Path('results');o.mkdir(exist_ok=True); d=pd.read_csv('analysis_meals.csv').merge(pd.read_csv('oof_predictions.csv')[['occasion_key','fold','M0_context','M1_reference','M2_image_raw','M3_image_ridge']+['ridge_'+n for n in N]],on='occasion_key',validate='one_to_one').sort_values(['patient_id','occasion_key']).reset_index(drop=True);sel=pd.read_csv('rf_selected.csv');pf=pd.read_csv('patient_folds.csv');assert d[['patient_id','fold']].drop_duplicates().merge(pf,on=['patient_id','fold']).shape[0]==42
    rr=Parallel(n_jobs=4)(delayed(fold)(f,d,sel) for f in sorted(d.fold.unique())); st,sim,err,cov=[pd.concat([r[j] for r in rr],ignore_index=True) for j in range(4)];st.to_csv(o/'frozen_predictions.csv',index=False);sim.to_csv(o/'simulation_predictions.csv',index=False);err.to_csv(o/'simulation_errors.csv',index=False);cov.to_csv(o/'coverage.csv',index=False)
    k='occasion_key'; y=d.iauc_positive_120.to_numpy(); st=d[[k,'patient_id','iauc_positive_120','M0_context','M1_reference','M2_image_raw','M3_image_ridge']].merge(st,on=k,validate='one_to_one');assert st[k].equals(d[k]); ids,idx=np.unique(d.patient_id,return_inverse=True); w=np.random.default_rng(20261207).multinomial(len(ids),np.ones(len(ids))/len(ids),size=5000);den=w@np.bincount(idx)
    mse={n:(st[n].to_numpy()-y)**2 for n in st.columns if n not in [k,'patient_id','iauc_positive_120','fold']}
    sim=sim.merge(d[[k,'iauc_positive_120']],on=k,validate='many_to_one');sim['se']=(sim.prediction-sim.iauc_positive_120)**2
    for n,s in sim.groupby('mode'):assert s.groupby(k).size().eq(R).all();mse[n]=s.groupby(k).se.mean().reindex(d[k]).to_numpy()
    b={n:np.sqrt(w@np.bincount(idx,weights=a)/den) for n,a in mse.items()}; rm={n:np.sqrt(a.mean()) for n,a in mse.items()}; mt=pd.DataFrame([dict(mode=n,rmse=v,lo=np.quantile(b[n],.025),hi=np.quantile(b[n],.975)) for n,v in rm.items()]);mt.to_csv(o/'metrics.csv',index=False)
    pairs=[('frozen_raw','frozen_ref'),('M2_image_raw','frozen_raw'),('frozen_calibrated','frozen_raw'),('frozen_conditional_joint','frozen_raw'),('retrained_conditional_joint','M2_image_raw'),('retrained_conditional_joint','frozen_conditional_joint')]+[(n,'frozen_conditional_joint') for n in rm if n.startswith('frozen_') and n not in ['frozen_ref','frozen_raw','frozen_calibrated','frozen_conditional_joint']]; ct=pd.DataFrame([dict(mode=a,reference=z,delta=rm[a]-rm[z],lo=np.quantile(b[a]-b[z],.025),hi=np.quantile(b[a]-b[z],.975)) for a,z in pairs]);ct.to_csv(o/'contrasts.csv',index=False);pd.DataFrame(b).to_csv(o/'bootstrap.csv',index=False)
    e=d[P].to_numpy()-d[N].to_numpy(); obs=e.std(axis=0,ddof=1);diag=[]; ref=d[[k]+N].rename(columns={n:'ref_'+n for n in N});err=err.merge(ref,on=k,validate='many_to_one')
    for n,s in err.groupby('mode'):
        a=s[N].to_numpy();z=a+s[['ref_'+n for n in N]].to_numpy();row=dict(mode=n,negative_any_pct=100*(z<0).any(axis=1).mean());
        for j,nut in enumerate(N):row.update({nut+'_mae':np.abs(a[:,j]).mean(),nut+'_bias':a[:,j].mean(),nut+'_sd_ratio':a[:,j].std(ddof=1)/obs[j],nut+'_negative_pct':100*(z[:,j]<0).mean()})
        diag.append(row)
    diag=pd.DataFrame(diag);diag.to_csv(o/'diagnostics.csv',index=False);tail=cov.support_distance>=cov.support_distance.quantile(.95); cols=[n+'_covered' for n in N]; pd.DataFrame([dict(group='all',n=len(cov),**cov[cols].mean().to_dict()),dict(group='top5pct',n=tail.sum(),**cov.loc[tail,cols].mean().to_dict()),dict(group='remaining',n=(~tail).sum(),**cov.loc[~tail,cols].mean().to_dict())]).to_csv(o/'coverage_summary.csv',index=False)
    print(mt.to_string(index=False));print(ct.to_string(index=False));print(diag.to_string(index=False));print(pd.read_csv(o/'coverage_summary.csv').to_string(index=False));(o/'metadata.json').write_text(json.dumps(dict(n=len(d),patients=len(ids),repetitions=R,k=20,seed=BASE,bootstrap=5000,input_sha256=hashlib.sha256(Path('analysis_meals.csv').read_bytes()).hexdigest(),sklearn=sklearn.__version__,numpy=np.__version__,python=platform.python_version()),indent=2))
if __name__=='__main__':main()
