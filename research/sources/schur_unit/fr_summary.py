import numpy as np,sys
x=np.genfromtxt(sys.argv[1],delimiter=',',names=True)
print(len(x),x['err'].max(),x['replay'].max())
for j in [0,1,5,15]:
 a=x[x['outer']==j] if j else x
 print(j,len(a),'rot negative',sum(a['exact']<=0))
 for k in ['bj','old','merit','schur']:
  print(k,np.round([np.median(a[k+'_rot']/a['exact']),np.median(a[k+'_work']/a['work']),np.median(a[k+'_proj']),np.median(a[k+'_cos']), np.median(a[k+'_rot']/a['bj_rot']),sum(abs(a[k+'_rot']-a['exact'])<abs(a['bj_rot']-a['exact'])),np.sum(a[k+'_rot']*a['exact'])/np.sum(a['exact']**2)],5))
