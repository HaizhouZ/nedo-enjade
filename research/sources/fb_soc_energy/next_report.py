import numpy as np
a=np.genfromtxt('segmented/next.csv',names=True,dtype=None,encoding='utf8',delimiter=',')
print('n, max fd, sign diff, full vs actual rms ratio, max',len(a),np.max(abs(a['fd']-a['derivative'])),sum(a['fd']*a['derivative']<0),np.median(abs(a['full']/a['after']-1)),np.max(abs(a['full']/a['after']-1)))
for m in ['clip','linear']:
 for j in [10,11,12,13,14,15,0]:
  b=a[(a['model']==m)&((a['outer']==j) if j else (a['outer']>=13))]
  if not len(b):continue
  print(m,j,len(b),*[sum(b[key]<0) for key in ['current_dot','derivative','merit_dot']],*[sum(b[key]<b[ref]) for key,ref in [('after','before'),('zero','before'),('full','zero'),('after','zero'),('tiny','zero'),('half','full')]],'overshoot',sum((b['derivative']<0)&(b['full']>b['zero'])),'med',*np.round([np.median(b[key])*1000 for key in ('before','zero','full','after')],3))
