import pandas as pd,numpy as np
from pathlib import Path
d=Path(__file__).resolve().parent
fn=['cubic_al_control_fb','cubic_al_embedded','cubic_al_embedded_high']
frames=[745,805,825,845,855,1075,1095,1195]
res=[];outliers={};base=None
for f in [d/f'{l}__{w}.csv' for l in fn for w in fn]+sorted(d.glob('head_*.csv')):
 a=pd.read_csv(f)
 z=a[a.j==15].set_index('frame');e=a[a.frame.isin(frames)]
 if base is None:base=z.R
 name=f.stem.replace(fn[2],'H').replace(fn[1],'C').replace(fn[0],'F')
 r=dict(method=name,n=len(z),R15=z.R.median(),p90=z.R.quantile(.9),over100=(z.R>100).sum(),max=z.R.max(),vsFB=sum(z.R<base.loc[z.index]),K15=z.K.median(),rhs=z.rhs.median())
 for j in [3,5,10,15]:
  x=e[e.j==j]
  for t in ['L','scale','pmax','R']:r[f'{t}{j}_bad']=x[t].median()
 res.append(r)
 outliers[name]=z.R.reindex(frames)
t=pd.DataFrame(res)
print(t[['method','n','R15','p90','over100','max','vsFB','K15','rhs','L15_bad','pmax5_bad','scale5_bad']].round(2).to_string(index=False))
print(pd.DataFrame(outliers).round(1).to_string())
t.to_csv(d/'table.csv',index=False);pd.DataFrame(outliers).to_csv(d/'outliers.csv')
