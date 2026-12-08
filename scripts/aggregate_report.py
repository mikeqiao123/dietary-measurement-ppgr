"""Public quick start: check aggregate contrasts and plot retained summary results."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
def main():
 out=ROOT/'outputs/aggregate_report';out.mkdir(parents=True,exist_ok=True)
 tab=pd.read_csv(ROOT/'data/aggregate/dual_stage7/tables/01_primary_prediction.csv');ac=pd.read_csv(ROOT/'data/aggregate/cgmacros_primary_ac400/metrics.csv').set_index('condition');checks=[]
 def check(name,condition):checks.append({'check':name,'passed':bool(condition)})
 for label,mode in [('Reference','logged'),('Raw ResNet50','actual_retrained')]:
  val=tab[(tab.cohort=='CGMacros')&(tab.model==label)].rmse.iloc[0];check(label,abs(val-ac.loc[mode,'pooled_RMSE'])<.0051)
 ref=tab[(tab.cohort=='CGMacros')&(tab.model=='Reference')].rmse.iloc[0];base=tab[(tab.cohort=='CGMacros')&(tab.model=='Context')].rmse.iloc[0];img=tab[(tab.cohort=='CGMacros')&(tab.model=='Raw ResNet50')].rmse.iloc[0];fraction=(base-img)/(base-ref);check('retained_incremental_RMSE_gain',abs(fraction-.256)<.001)
 fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
 for ax,cohort in zip(axes,['CGMacros','Shanghai']):
  t=tab[(tab.cohort==cohort)&tab.rmse.notna()];ax.plot(t.rmse,np.arange(len(t)),'o',color='#216C91');ax.set_yticks(np.arange(len(t)),t.model);ax.invert_yaxis();ax.set_title(cohort);ax.set_xlabel('Retained OOF RMSE (mg/dL·min)');ax.grid(axis='x',alpha=.2)
 fig.savefig(out/'retained_prediction_summary.svg');fig.savefig(out/'retained_prediction_summary.png',dpi=180);plt.close(fig)
 (out/'checks.json').write_text(json.dumps({'checks':checks,'image_fraction_of_logged_gain':fraction,'scope':'Arithmetic checks on retained aggregate tables; no model refitting.'},indent=2));assert all(x['passed'] for x in checks);print(f'{len(checks)} public aggregate checks passed; output: {out}')
if __name__=='__main__':main()
