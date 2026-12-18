import pandas as pd,json
from pathlib import Path
for arm in ('linear','radial'):
 d=Path(arm)/'short'
 x=pd.read_json(d/'train.jsonl',lines=True)
 print(arm)
 x['steps']=x.step.diff().fillna(1)
 x['t']=x.steps/x.steps_per_s
 x['valid']=x.backprop_fraction*x.steps
 print('overall speed',1200/x.t.sum(),'bp',x.valid.sum()/1200)
 x=x.query('step>=100')
 print(x.groupby('source')[['direction_saturated','scale_saturated','global_peak','query_grad','grad_norm','backprop_fraction','descent_fraction']].mean().round(6).to_string())
 print(x.groupby('source')[['direction_saturated','scale_saturated','grad_norm']].max().round(6))
 if (d/'val_001200.json').exists():
  z=json.load((d/'val_001200.json').open());print({k:v for k,v in z.items() if not isinstance(v,list)})
  for k in ['records','warm_records']:
   print(k,{r['family']:float('%.5g'%r.get('force_rms_N',-1)) for r in z[k] if r.get('outer')==15 or not r.get('valid')})
if Path('probe.csv').exists():
 x=pd.read_csv('probe.csv')
 print(x.groupby(['weights','compress']).mean().round(6).to_string())
 print(x.groupby(['weights','compress']).median().round(6).to_string())
