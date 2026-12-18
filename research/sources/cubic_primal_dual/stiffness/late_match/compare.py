import pandas as pd,numpy as np
from pathlib import Path
rows=[]
for name,glob in [('FB','native_0_0_0.csv'),('original','held_500000_*.csv'),('initial','held_4532028_*.csv'),('matched50','held_28000000_*.csv'),('matched90','held_300000000_*.csv'),('matchedRMS','held_160000000_*.csv')]:
 p,=Path('.').glob(glob)
 d=pd.read_csv(p).query('frame%20==15')
 assert not d[['rhs','applied']].isna().any().any()
 assert len(d)==180 and d.frame.nunique()==30
 y=d.query('j==15').set_index('frame').copy()
 if name=='FB':
  lam=pd.read_csv('native_derivative.csv')
  for part in ['ball','cloth','ground']:
   r=lam[lam.group==part].set_index('frame')
   y[part+'_rms']=r.krms
   y[part+'_kp']=r.kprms
  ref=y
 else:
  print(name, 'max K check',d.query('j==15').filter(regex='_check$').max().max())
 for k in [0,1,5,10,14]:
  for f in ['applied','rhs','ball','ground','cloth']:
   y[f+str(k)]=d[d.j.eq(k)].set_index('frame')[f]
 for k in ['rhs','applied']:
  y[k+'_5']=y[k]/y[k+'5']
  y[k+'_0']=y[k]/y[k+'0']
  y[k+'_vsfb']=y[k]/ref[k]
 for k in ['ball','cloth','ground']:
  y[k+'_rate']=y[k+'_kp']/y[k+'_rms']*1e-6
 y['variant']=name
 rows.append(y)
r=pd.concat(rows)
r.to_csv('paired.csv')
g=r.groupby('variant',sort=False)
s=g.median(numeric_only=True)
s['wins']=g.applied_vsfb.apply(lambda a:(a<1).sum())
s['rhswins']=g.rhs_vsfb.apply(lambda a:(a<1).sum())
s['applied_p90']=g.applied.quantile(.9)
s.to_csv('summary.csv')
print(s.round(4).T.to_string())
