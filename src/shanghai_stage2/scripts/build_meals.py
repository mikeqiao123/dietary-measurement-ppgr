from pathlib import Path
import pandas as pd,numpy as np,re,json
from collections import Counter
ROOT=Path('.')
OUT=ROOT/'stage2_output';OUT.mkdir(exist_ok=True)
def load(p):return pd.read_csv(next(ROOT.glob('D-FOOD/**/'+p)))
raw=load('component_level_truth.csv'); manifest=load('image_level_aggregated_truth.csv'); pred=load('PRIMARY_patient_safe_recalibrated_predictions.csv')
# Confirm source raw labels equal the retained component table.
original=pd.read_excel(ROOT/'D-FOOD/truth/truth_raw.xlsx');print('truth raw',original.shape,original.columns.tolist())
assert len(original)==len(raw)
original.columns=raw.columns
original[['image_id','date_meal']]=original[['image_id','date_meal']].ffill()
for col in raw.columns:
 if pd.api.types.is_numeric_dtype(raw[col]):
  assert np.allclose(pd.to_numeric(original[col]),raw[col],equal_nan=True),col
 else:
  assert original[col].astype(str).str.strip().equals(raw[col].astype(str).str.strip()),col
# one representative per likely multi-view unit; average predictions across eligible views
nut=['kcal','carb_g','protein_g','fat_g']; pcols=['pred_'+n for n in nut]; rcols=['recal_'+n for n in nut]
reps=manifest.sort_values('image_id').drop_duplicates('composition_unit_id'); comp=raw.merge(reps[['image_id','composition_unit_id','occasion_key']],on='image_id',validate='many_to_one')
# verify nutrient agreement within the conservative composition unit
assert manifest.groupby('composition_unit_id')[nut].nunique().max().max()==1
units=pred.groupby('composition_unit_id').agg(**{k:(k,'mean') for k in pcols+rcols},n_pred_images=('image_id','size')).reset_index()
reps=reps.merge(units,on='composition_unit_id',how='left',validate='one_to_one')
meals=[]
for key,g in reps.groupby('occasion_key'):
 c=comp[comp.occasion_key==key]; dm=g.date_meal.iloc[0]; date,meal=re.fullmatch(r'(\d+/\d+/\d+)/?(\w+)',dm).groups();
 sig=tuple(sorted(round(float(v),4) for v in c.weight_g))
 row=dict(occasion_key=key,patient_id=int(g.patient_id.iloc[0]),date=pd.Timestamp(date).date().isoformat(),meal=meal,weight_sig=sig,food_items=' | '.join(f'{n} {w:g}g' for n,w in zip(c.food_name,c.weight_g)),n_units=len(g),n_components=len(c),n_units_with_prediction=int(g.n_pred_images.notna().sum()),n_pred_images=int(g.n_pred_images.sum()))
 row.update({k:float(g[k].sum(min_count=len(g))) for k in nut+pcols+rcols});meals.append(row)
m=pd.DataFrame(meals);m.to_csv(OUT/'all_dfood_meals.csv',index=False)
# Clinical records: keep sessions separate; unify explicitly documented column aliases.
x=pd.read_pickle('clinical.pkl') if (ROOT/'clinical.pkl').exists() else __import__('read_clinical').read_all(ROOT)
x['time']=pd.to_datetime(x.Date,format='mixed',errors='coerce'); x=x[x.time.notna()].copy();x['glucose']=pd.to_numeric(x['CGM (mg / dl)'].combine_first(x['CGM ']),errors='coerce')
x['diet']=x['Dietary intake'].fillna('').astype(str).str.strip(); x['diet_cn']=x['饮食'].fillna('').astype(str).str.strip(); x['event']=(x.diet!='')|(x.diet_cn!='');x['date']=x.time.dt.date.astype(str)
# breakfast 04-10, lunch 10-15, dinner 15-21; sensitivity not yet performed.
def meal_label(t):
 h=t.hour+t.minute/60
 return 'Breakfast' if 4<=h<10 else 'Lunch' if 10<=h<15 else 'Dinner' if 15<=h<21 else 'Other'
def signature(s):
 lines=[l.strip() for l in s.splitlines() if l.strip()]; vals=[]
 for l in lines:
  a=re.fullmatch(r'.+?\s+(\d+(?:\.\d+)?)\s*g[.]?',l,flags=re.I)
  if not a:return None
  vals.append(round(float(a.group(1)),4))
 return tuple(sorted(vals)) if vals else None
cl=x[x.event].copy();cl['meal']=cl.time.map(meal_label);cl['weight_sig']=cl.diet.map(signature);cl=cl[cl.weight_sig.notna()].copy();cl=cl.drop_duplicates(['source','time','diet']);
# All fully specified food weight vectors (>=3) matched exactly, not approximate.
a=m[m.n_components>=3].merge(cl[['source','clinical_id','time','date','meal','weight_sig','diet']],on=['date','meal','weight_sig'],how='inner');
a['clinical_event']=a.source+'|'+a.time.astype(str)
print('match candidate rows',len(a),'pairs',a.groupby(['patient_id','clinical_id']).ngroups)
# uniqueness at both ends, then require 2 distinct matched occasions; exclude ambiguous patient pairs entirely.
a=a[(a.groupby('occasion_key').clinical_event.transform('nunique')==1)&(a.groupby('clinical_event').occasion_key.transform('nunique')==1)].copy()
pairs=a.groupby(['patient_id','clinical_id']).agg(n_exact=('occasion_key','nunique'),n_dates=('date','nunique')).reset_index();pairs=pairs[pairs.n_exact>=2].copy();pairs=pairs[(pairs.groupby('patient_id').clinical_id.transform('nunique')==1)&(pairs.groupby('clinical_id').patient_id.transform('nunique')==1)]
# All matches incl <3 items after patient correspondence, separately retained, strict primary uses >=3.
matched=a.merge(pairs,on=['patient_id','clinical_id'],validate='many_to_one');
extra=m[m.n_components<3].merge(cl[['source','clinical_id','time','date','meal','weight_sig','diet']],on=['date','meal','weight_sig']).merge(pairs,on=['patient_id','clinical_id']);print('pairs',len(pairs),'strict',len(matched),'low component',len(extra));
pairs.to_csv(OUT/'inferred_patient_links.csv',index=False)
# Join clinical covariates by session rather than patient, HbA1c IFCC conversion to NGSP.
s=pd.concat([pd.read_excel(p) for p in ROOT.glob('Shanghai_T?DM_Summary.xlsx')],ignore_index=True);s=s.rename(columns={'Patient Number':'source','Gender (Female=1, Male=2)':'gender_code','Age (years)':'age','BMI (kg/m2)':'bmi','HbA1c (mmol/mol)':'hba1c_ifcc','Type of Diabetes':'diabetes_type'});s['source']=s.source.astype(str).str.strip();assert s.source.is_unique
s['hba1c_pct']=pd.to_numeric(s.hba1c_ifcc,errors='coerce')*0.09148+2.152; s['gender']=s.gender_code.map({1:'Female',2:'Male'});
matched=matched.merge(s[['source','age','bmi','gender','hba1c_ifcc','hba1c_pct','diabetes_type']],on='source',how='left',validate='many_to_one')
# Record native glucose quality and outcome; require bracketed endpoints, no interpolation across >16 min,
# >=8 observed points within 0..120; any subsequent annotated event <120 min excluded, even unavailable meal.
# 16-min allowance accounts for minute resolution; strict 15-min sensitivity separately flagged.
rows=[];curves=[]
for r in matched.itertuples():
 d=x[x.source==r.source]; t=r.time; off=(d.time-t).dt.total_seconds()/60
 q=pd.DataFrame({'minute':off,'g':d.glucose});q=q[q.g.notna() & q.g.gt(0) & q.minute.between(-16,136)].sort_values('minute');
 conflict=q.groupby('minute').g.nunique().gt(1).any();q=q.drop_duplicates('minute');v=q.minute.to_numpy();g=q.g.to_numpy();native=(v>=0)&(v<=120)
 later=bool(((off>0)&(off<120)&d.event).any());complete=r.n_units==r.n_units_with_prediction
 ok=len(v)>1 and v.min()<=0 and v.max()>=120 and native.sum()>=8 and not conflict
 gaps=np.diff(v);maxgap=float(gaps.max()) if len(gaps) else np.nan
 if ok:
  core=v[native];lo=v[v<=0].max();hi=v[v>=120].min(); vv=v[(v>=lo)&(v<=hi)]; maxgap=float(np.diff(vv).max());ok=maxgap<=16
 ctx=all(pd.notna(k) for k in [r.age,r.bmi,r.gender,r.hba1c_pct]);eligible=bool(ok and complete and not later and ctx)
 row=dict(occasion_key=r.occasion_key,complete_prediction=complete,subsequent_eating= later,glucose_quality=bool(ok),n_native_cgm=int(native.sum()),max_gap_min=maxgap,conflicting_cgm=bool(conflict),complete_context=ctx,eligible=eligible,baseline_glucose=np.nan,iauc_positive_120=np.nan,strict_15min=False,exact_start=False)
 if ok:
  tt=np.unique(np.r_[0,v[native],120]); gg=np.interp(tt,v,g); base=gg[0];inc=np.maximum(gg-base,0); y=float(np.trapezoid(inc,tt));row.update(baseline_glucose=float(base),iauc_positive_120=y,strict_15min=maxgap<=15,exact_start=bool((v==0).any()))
  if eligible:
   curves.extend(dict(occasion_key=r.occasion_key,minute=float(ti),glucose=float(gi),positive_increment=float(ii),interpolated=not bool((v==ti).any())) for ti,gi,ii in zip(tt,gg,inc))
 rows.append(row)
matched=matched.merge(pd.DataFrame(rows),on='occasion_key',validate='one_to_one');matched['hour']=matched.time.dt.hour+matched.time.dt.minute/60;matched['sin_hour']=np.sin(2*np.pi*matched.hour/24);matched['cos_hour']=np.cos(2*np.pi*matched.hour/24)
matched.to_csv(OUT/'matched_meals_with_qc.csv',index=False);final=matched[matched.eligible].copy();final.to_csv(OUT/'analysis_meals.csv',index=False);pd.DataFrame(curves).to_csv(OUT/'glucose_curves.csv',index=False)
counts={'original_meals':len(m),'complete_predictions_all':int((m.n_units==m.n_units_with_prediction).sum()),'patient_links':len(pairs),'strict_exact_matches':len(matched),'complete_predictions':int(matched.complete_prediction.sum()),'complete_and_no_subsequent':int((matched.complete_prediction&~matched.subsequent_eating).sum()),'complete_no_subsequent_and_cgm_quality':int((matched.complete_prediction&~matched.subsequent_eating&matched.glucose_quality).sum()),'final_meals':len(final),'final_participants':final.patient_id.nunique(),'strict15_final':int(final.strict_15min.sum()),'exact_start_final':int(final.exact_start.sum()),'diabetes_type':final.diabetes_type.value_counts().to_dict(),'low_component_candidate_matches_not_used':len(extra)}
print(json.dumps(counts,indent=2));print(final[nut+pcols+rcols+['baseline_glucose','iauc_positive_120']].describe().to_string());print('MAE', {n:[float((final['pred_'+n]-final[n]).abs().mean()),float((final['recal_'+n]-final[n]).abs().mean())] for n in nut});(OUT/'summary.json').write_text(json.dumps(counts,indent=2))
