import numpy as np
for path in ['friction130.csv','friction130_small.csv']:
 a=np.genfromtxt(path,delimiter=',',names=True)
 print(path,len(a))
 for j in [0,1,5,15]:
  x=a if j==0 else a[a['outer']==j]
  print(j,len(x))
  for k in ['bj','old','merit','schur']:
   r=x[k+'_rot'];w=x[k+'_work']
   print(k,'rot/exact slope, rot/bj slope, median work/exact, work/bj, cos, wins', np.round([r@x['exact']/(x['exact']@x['exact']),r@x['bj_rot']/(x['bj_rot']@x['bj_rot']),np.median(w/x['work']),np.median(w/x['bj_work']),np.median(x[k+'_cos']),sum(abs(r-x['exact'])<abs(x['bj_rot']-x['exact']))],5))
