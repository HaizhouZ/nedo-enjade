import json,statistics as st
from pathlib import Path
import pandas as pd
methods=['linear','radial','soft8','poolonly']
scores=[];outputs={}
for arm in methods:
 root=Path(arm)/'short'
 t=pd.read_json(root/'train.jsonl',lines=True)
 z=json.load((root/'val_001200.json').open())
 delta=t.step.diff().fillna(t.step.iloc[0])
 train=t.iloc[1:]
 scores.append(dict(arm=arm,updates_s=1200/(delta/t.steps_per_s).sum(),valid_pct=(t.backprop_fraction*delta).sum()/12,
   sampled_d_sat_pct=train.direction_saturated.mean()*100,sampled_s_sat_pct=train.scale_saturated.mean()*100,
   sampled_grad_med=train.grad_norm.median(),cold=z['complete'],warm=z['warm_committed']))
 for k in ['records','warm_records']:
  outputs[arm,k]={(r['family'],r['clip'],r['frame']):r['force_rms_N'] for r in z[k] if r.get('outer')==15 and r.get('valid')}
for k in ['records','warm_records']:
 common=set.intersection(*(set(outputs[m,k]) for m in methods))
 print(k,len(common))
 for row in scores:
  a=row['arm'];r=outputs[a,k];base=outputs['linear',k]
  pair=set(r)&set(base)
  row[k+'_paired_n']=len(pair);row[k+'_paired_wins']=sum(r[i]<base[i] for i in pair)
  if common:row[k+'_matched_median_N']=st.median(r[i] for i in common)
  print(a,' '.join('%s=%.4g'%(i[0],r[i]) for i in sorted(r)))
df=pd.DataFrame(scores)
df.to_csv('results.csv',index=False)
print(df.round(5).to_string(index=False))
