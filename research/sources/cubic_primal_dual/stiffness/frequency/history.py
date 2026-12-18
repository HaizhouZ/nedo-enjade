from pathlib import Path
import numpy as np,pandas as pd
l=[]
for m in ('fb','matched','soft'):
 if not Path(m+'_rollout.csv').exists():continue
 v=pd.read_csv(m+'_rollout.csv')
 assert v.shape[0]==30*16*9
 l.append(v.assign(law=m))
r=pd.concat(l)
g=r.groupby(['law','mode','j'])
q=g.median(numeric_only=True)
q['p90']=g.total.quantile(.9)
q['above1']=r.assign(hi=r.total>1).groupby(['law','mode','j']).hi.sum()
q.to_csv('rollout_summary.csv')
print(q.total.unstack()[[0,1,2,3,5,10,15]].round(3).to_string())
print(q.query('j==15 and mode in ["adjacent","layer4","rotation","noise"]')[['projection','other','p90','above1']].round(4))
