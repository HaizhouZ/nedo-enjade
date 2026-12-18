import numpy as np
a=np.genfromtxt('recovery_trace/growth.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
for m in ['pcg','native']:
 b=a[a['method']==m]
 for th in [.05,.25,1]:
  z=b[(b['R0']>1.e-6)&(b['R']>b['R0']*(1+th))&(b['speed']>.01)]
  print(m,th,len(z),'raw > asm, rec>old',np.mean(z['raw']>z['F']),np.mean(z['outT']>z['T0']),'delta fractions',np.quantile((z['raw']-z['F'])/(z['R']-z['R0']),[.25,.5,.75]))
  if m=='native':
   z=z[(z['altR']>z['R0']*(1+th))&(z['altv']>.01)]
   print('both growing',len(z),'Tsum / Rsum',z['outT'].sum()/z['R'].sum(),z['altT'].sum()/z['altR'].sum(),'Traw rises',np.mean(z['raw']>z['F']),np.mean(z['altraw']>z['F']),'median change',np.median(z['raw']-z['F']),np.median(z['altraw']-z['F']))
