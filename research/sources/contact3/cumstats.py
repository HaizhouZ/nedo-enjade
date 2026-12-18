import numpy as np,sys
x=np.genfromtxt('cumulative_250000.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
for m in ['NeDO','BJ','BJhalf','BJthird']:
 for i in (1,5,15,30):
  a=x[(x['method']==m)&(x['i']==i)]
  r=a['rot'];s=a['exact']
  print(m,i,len(a),np.round([100*(r@s)/(s@s),100*np.median(r/s),np.median(a['residual']),sum(a['residual']>1),100*np.median(a['work'])],4))
