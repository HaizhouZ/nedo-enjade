import pandas as pd, numpy as np
from pathlib import Path
d=Path(__file__).resolve().parent
a=pd.concat([pd.read_csv(d/f'forced_other_{law}.csv') for law in 'CF'])
print('n',len(a),'valid',a.valid.sum(),'position err',a.pos_err.quantile([.5,.95,1]).values,'nonidentical',sum(a.pos_err!=0))
x=a[(a.valid==1)&(a.pos_err==0)].copy()
for l in 'FC':
 for axis in 'xyz':
  x[l+axis]=np.where(x.trajectory==l,x['own_'+axis],x['alt_'+axis])
 x[l+'shrink']=100*(x[l+'z']>0)
x['diff']=x.Fz-x.Cz
x['C_up_F_down']=100*((x.Cz<0)&(x.Fz>0))
x['F_up_C_down']=100*((x.Fz<0)&(x.Cz>0))
x['each']=((x.Fx+x.Fy+x.Fz)-(x.Cx+x.Cy+x.Cz))/3.
v=['Fz','Cz','diff','Fshrink','Cshrink','C_up_F_down','F_up_C_down','each']
by=x.groupby(['trajectory','j'])[v].mean()
by['count']=x.groupby(['trajectory','j']).size()
by.to_csv(d/'same_trial.csv')
print(by.round(4).to_string())
print(x.groupby(['source','j']).mean(numeric_only=True)['diff'].unstack().round(3))
print(x.groupby(['step','j']).mean(numeric_only=True)['diff'].unstack().round(3))
for j in [[3],[3,4,5]]:
 s=x[x.j.isin(j)]
 print(s[v].mean().round(4))
 print('mean over family',s.groupby('source')['diff'].mean().round(4))
 for m in ['F','C','FC']:
  w=s[s.trajectory.isin(list(m))].groupby('source')['diff'].mean().values
  print(m, np.percentile(np.random.default_rng(416).choice(w,(20000,len(w)),replace=True).mean(1),[2.5,97.5]))
