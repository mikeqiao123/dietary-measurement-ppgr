from pathlib import Path
import pandas as pd, numpy as np, sys, json, hashlib, shutil
import sklearn
p=Path(__file__).resolve().parent
r=p/'results'; s=p/'shanghai_stage5'; t=p/'tables';t.mkdir(exist_ok=True)
metrics=[]; contrasts=[]; maes=[]
for cohort, n, npid, m, c, a in [('CGMacros',1378,45,r/'metrics.csv',r/'contrasts.csv',r/'equal_mae.csv'),('Shanghai',326,42,s/'feasible_sign_metrics.csv',s/'feasible_sign_contrasts.csv',s/'feasible_sign_mae.csv')]:
 for file, rows in [(m,metrics),(c,contrasts),(a,maes)]:
  df=pd.read_csv(file).rename(columns={'Calories':'kcal','Carbs':'carb_g','Protein':'protein_g','Fat':'fat_g'});df.insert(0,'cohort',cohort);df['n_meals']=n;df['n_participants']=npid;rows.append(df)
for file, rows in [('equal_mae_ppgr_metrics.csv',metrics),('equal_mae_ppgr_contrasts.csv',contrasts),('equal_mae_nutrient_metrics.csv',maes)]:pd.concat(rows,ignore_index=True).to_csv(t/file,index=False)
d=pd.read_csv(r/'reference_check_oof.csv'); pred=pd.read_csv(r/'predictions.csv'); err=pd.read_csv(r/'errors.csv'); assert len(d)==1378 and d.participant.nunique()==45 and d.groupby('participant').fold.nunique().eq(1).all();assert len(pred)==len(err)==1378*20*4; assert not pred.duplicated(['index','mode','rep']).any();assert not err.duplicated(['index','mode','rep']).any();
abs_errors=err.pivot(index=['index','rep'],columns='mode',values=['Calories','Carbs','Protein','Fat']);
for nut in ['Calories','Carbs','Protein','Fat']:
 a=abs_errors[nut].abs().to_numpy();assert np.allclose(a,a[:,[0]])
meta={'n_meals':len(d),'n_participants':d.participant.nunique(),'n_outer_folds':5,'n_draws':20,'n_bootstrap':5000,'neighbor_count':20,'rmse_definition':'sqrt(mean over meals and draws of squared prediction errors)','historical_ref_rmse':float(np.sqrt(np.mean((d.historical_reference-d.observed)**2))),'refit_ref_rmse':float(np.sqrt(np.mean((d.refit_reference-d.observed)**2))),'refit_actual_image_rmse':float(np.sqrt(np.mean((d.refit_actual_image-d.observed)**2))),'historical_vs_refit_prediction_rmse':float(np.sqrt(np.mean((d.historical_reference-d.refit_reference)**2))),'historical_predictions_exact':False,'software':{'python':sys.version,'sklearn':sklearn.__version__,'numpy':np.__version__,'pandas':pd.__version__},'input_hashes':{x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in (p/'input').glob('*.csv') if x.name in ['image_nutrition_predictions_1378.csv','FROZEN_OUTER_FOLD_ASSIGNMENT.csv','stage1C_paired_OOF_predictions_1378.csv','inner_cv_selected_hyperparameters.csv']}}
(r/'metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
print(meta)
