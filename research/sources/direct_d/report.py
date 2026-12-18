import numpy as np,sys
from pathlib import Path
def load(p):
 return np.atleast_1d(np.genfromtxt(p,delimiter=',',names=True,dtype=None,encoding='utf8'))
a=load('live.csv')
b=load('../stationary/paired.csv')
q=a[a['kind']=='quad'];m=a[a['kind']=='merit']
print(len(q),len(m))
frames=sorted(set(q['frame'])&set(m['frame']))
frames=[f for f in frames if (m['frame']==f).sum()==30 and (q['frame']==f).sum()==30]
sel=lambda a:a[np.isin(a['frame'],frames)]
q,m=map(sel,[q,m]);b=sel(b)
assert np.array_equal(m['frame'],q['frame']) and np.array_equal(m['outer'],q['outer'])
print('complete',frames,'max same-start delta',np.max(abs(m['pre'][::30]-q['pre'][::30])),np.max(abs(b['pre'][::120]-q['pre'][::30])))
print('trial binding max',a['trial_error'].max(),'force consistency',a['mismatch'].max(),'diag',a['diag'].max(),a['status'].max())
print('first q m',np.max(abs(q['rhs'][::30]-m['rhs'][::30])))
print('pre',np.median(q['pre'][::30]))
for j in [1,2,3,5,10,15,20,30]:
 print(j,*[np.median(d['rhs'][j-1::30]) for d in [q,m]],'wins',sum(q['rhs'][j-1::30]<m['rhs'][j-1::30]),'ref',np.median(b['rhs'][j-1::120]))
for d in (q,m):
 print(d[0]['kind'],'ms',np.median(d['ms'][1:]),'time/frame',np.median(d['ms'].reshape(-1,30).sum(1)),'calls',np.median(d['calls']),'accepted',np.median(d['accepted']),'stops',np.unique(d['stop'],return_counts=True),'decreased M',np.mean(d['merit']<0),'better rhs',np.mean(d['rhs']<d['pre']),'linear',np.quantile(d['linear'],[.5,.9,1]))
 for th in [1e-2,1e-3,5e-4,1e-4]:
  times=[np.flatnonzero(row<th)[0]+1 for row in d['rhs'].reshape(-1,30) if np.any(row<th)]
  print(th,len(times),np.median(times) if times else '--')
 print('last',d['rhs'][29::30])
if Path('fixed.csv').exists():
 f=load('fixed.csv')
 if len(f)>0:
  for j in [0,1,2,5,10,20,50,100,200,-1]:
   t=f[f['inner']==j] if j>=0 else np.array([f[f['frame']==k][-1] for k in np.unique(f['frame'])])
   if len(t):print(j,len(t),*[np.median(t[key]) for key in ('fixed_merit','live_merit','rhs','fixed_grad','live_grad','calls')])
