import numpy as np
from pathlib import Path
root=Path(__file__).resolve().parent
a=np.genfromtxt(root/'paired.csv',delimiter=',',names=True)
b=np.genfromtxt(root/'fb.csv',delimiter=',',names=True)
assert len(a)==360 and np.isfinite(a.view(float)).all()
for name in ['frame','outer']:assert np.array_equal(a[name],b[name])
for tag in ['all','ball','contact']:
 for key,old in [('raw',''),('old','same')]:np.testing.assert_allclose(a[tag+key+'cos'],b[tag+old+'cos'],atol=1e-10)
for name in ['hcheck','preerr','posterr','preballerr','postballerr']:print(name,np.percentile(a[name],[50,95,100]))
for tag in ['all','ball','contact']:
 for j in [0,1,5,15]:
  d=a if not j else a[a['outer']==j]
  for end in ['','post']:
   def cols(k):return np.array([d[tag+t+end+k] for t in ('raw','old','new')])
   c=cols('cos');h=cols('abs')
   print(tag,j,end or 'pre','cos',np.round(np.median(c,1),4),'norm error / Hs',np.round(np.median(h,1),4),'new > raw,old',sum(c[2]>c[0]),sum(c[2]>c[1]),'gain',np.round(np.median(cols('gain'),1),3),'positive',np.sum(cols('sy')>0,1))
