from pathlib import Path
import pandas as pd,numpy as np
d=Path(__file__).resolve().parent
rows=[]
for name in ('old','embed'):
 f=d/f'smooth_{name}.csv'
 if not f.exists():continue
 z=pd.read_csv(f);idx=['frame','j']
 print(name,len(z))
 x=z.pivot(index=idx,columns='mode',values='R')
 end=x.xs(15,level='j');init=x.xs(5,level='j')
 for arm in x.columns:
  if end[arm].count()<60:continue
  a=end[arm];r=100*(a/end.raw-1)
  rng=np.random.default_rng(317)
  lo,hi=np.percentile(np.median(r.values[rng.integers(0,60,(5000,60))],axis=1),[2.5,97.5])
  t=z[(z['mode']==arm)&(z.j==15)]
  rows.append(dict(model=name,variant=arm,R5=init[arm].median(),R15=a.median(),R90=a.quantile(.9),rhs=t.rhs.median(),remain=100*(a/init[arm]).median(),better=(r<0).sum(),pct=r.median(),lo=lo,hi=hi,contacts=t.changed.median(),dK=100*t.dK.median()))
b=pd.DataFrame(rows);print(b.round(3).to_string(index=False));b.to_csv(d/'smooth_summary.csv',index=False)
