import numpy as np,os
for name in ['pcg100','pcg8','clip','linear']:
 path='segmented/'+name+'.csv'
 if not os.path.exists(path):continue
 a=np.genfromtxt(path,names=True,delimiter=',')
 p=name.startswith('pcg')
 print(name,len(a))
 for lo,hi in [(600,800),(800,900),(900,1000),(1000,1100),(1100,1200),(800,1000),(600,1200)]:
  b=a[(a['frame']>lo)&(a['frame']<=hi)&(a['outer']==(5 if p else 15))]
  if len(b)==0:continue
  m=lambda k:b[k].mean()
  vals=[m('rms'),m('torque'),abs(b['torque']).mean(),m('radial'),abs(b['radial']).mean(),m('It'),m('Ir')]
  if not p:vals+=[m(k) for k in ['dt','dr','cosF','cosDiff','pF','pDiff','gt','gr']]+[(b[x]*b[y]>0).mean() for x,y in [('gt','torque'),('gr','radial'),('gt','dt'),('gr','dr'),('pt','dt'),('pr','dr')]]
  print(lo,*np.round(vals,4))
 if not p:
  print('maxerr',a['err'].max(),'grad range',a['pnorm'].min(),a['pnorm'].max(),'alpha',np.unique(a['alpha'],return_counts=True))
  for j in [1,5,10,15]:
   b=a[(a['frame']>800)&(a['frame']<1000)&(a['outer']==j)]
   if len(b):print(j,*np.round([m(k) for k in ['rms','torque','radial','gt','gr','dt','dr','cosF','cosDiff','pDiff','pt','pr']]+[(b[x]*b[y]>0).mean() for x,y in [('gt','dt'),('gr','dr'),('pt','dt'),('pr','dr')]],4))
