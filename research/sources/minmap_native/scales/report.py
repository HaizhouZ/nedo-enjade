import pandas as pd,numpy as np
from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parent)
out=[]
for t in 'NM':
 data=pd.read_csv(f'branch_{t}.csv')
 x=data.pivot(index=['j','frame'],columns='factor',values='R')
 g=data.pivot(index=['j','frame'],columns='factor',values='grad')[1.]
 assert x.shape==(420,4)
 assert data.groupby(['frame','j']).dx0.nunique().max()==1
 for j,q in x.groupby(level=0):
  b=q[1.]
  e=q[1.00000001]
  up=q[1.2]<b
  pref=g.loc[q.index]<0
  out.append([t,j,(np.abs(e/b-1)).max(),b.median(),sum(up),sum(q[.8]<b),100*(q[1.2]/b-1).median(),100*(q[.8]/b-1).median(),pref.sum(),sum(up&~pref)])
r=pd.DataFrame(out,columns='method round max_repeat_relative R_mN larger_wins smaller_wins up_percent down_percent grad_prefers_larger up_win_grad_smaller'.split())
r.to_csv('single_step.csv',index=False)
print(r.round(5).to_string(index=False))
for t in 'MN':
 x=pd.read_csv(f'detail_{t}.csv')
 y=x[x.frame.isin([745,805,825,845,855,1075,1095,1195])]
 print(t,'old difficult',y.groupby('j')[['N_gainz','M_gainz','C_gainz','scalez','actualz','Kload']].median().iloc[:5].round(3).to_string())
