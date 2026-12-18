import pandas as pd,numpy as np
from pathlib import Path
d=Path(__file__).resolve().parent
ix=[745,805,825,845,855,1075,1095,1195]
for f in sorted(d.glob('signal_??.csv')):
 x=pd.read_csv(f)
 if len(x)!=300:continue
 print(f.name, x.verify.max())
 for g in [x,x[x.frame.isin(ix)]]:
  t=g[g.j==3]
  print(len(t),'prefer up',sum(t.grad<0),'prefer other',sum(t.dot_target<0),'prefer z up',sum(t.grad_z<0))
  print('gradient terms (mJ), z gain', (t[['grad','bulk','normal','tangent','deep','shallow']].median()*1000).round(2).to_dict(),t.gain_z.median().round(2),t.other_gain_z.median().round(2))
rows=[]
for f in sorted(d.glob('recip_*.csv'))+sorted(d.glob('constant_r3*.csv')):
 a=pd.read_csv(f)
 t=a[a.j==15];q=a[a.j==3]
 rows.append([f.stem,len(t),q.R.median(),t.R.median(),t.R.quantile(.9),t.R.max(),(t.R>100).sum(),t[t.frame.isin(ix)].R.median(),t.rhs.median()])
r=pd.DataFrame(rows,columns='arm n R3 R15 R90 max over100 tail8 rhs'.split())
print(r.round(2).to_string(index=False));r.to_csv('reciprocal.csv',index=False)
