import numpy as np
from pathlib import Path
root=Path('cubic_response')
d=np.loadtxt(root/'drift.csv',delimiter=',')[:,1]
print('drift median,max',np.median(d),d.max())
for path,tags in [(root/'response.csv',['d5','d8','bj']),('../schur_unit/friction130.csv',['old','bj'])]:
 a=np.genfromtxt(path,delimiter=',',names=True)
 print(path,len(a),a['err'].max())
 for j in [0,1,5,15]:
  x=a if j==0 else a[a['outer']==j]
  for t in tags:
   e=x['exact'];r=x[t+'_rot'];b=x['bj_rot']
   print(j,t,'slope,median,vs bj,work,cos',np.round([100*r@e/(e@e),100*np.median(r/e),100*r@b/(b@b),100*np.median(x[t+'_work']/x['work']),np.median(x[t+'_cos'])],4))
 if len(a)==360:
  fs=np.unique(a['frame']);ii=np.random.default_rng(317).integers(len(fs),size=(3000,len(fs)))
  for t in tags:
   u=np.array([[x[t+'_rot']@x['exact'],x['exact']@x['exact']] for x in (a[a['frame']==k] for k in fs)])
   z=u[ii].sum(1);print(t,'resample',np.percentile(100*z[:,0]/z[:,1],[2.5,97.5]))
