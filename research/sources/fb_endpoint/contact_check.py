import numpy as np
for mode in ['warm','common']:
 s=np.load('complement/'+mode+'.npz')
 for m in ['native','raw','projected','pcg']:
  if m=='pcg':
   s=np.load('../fb_olddual/complement/'+mode+'.npz')
   if '605_0_15' not in s:continue
  keys=[f'{k}_{0 if m=="pcg" else m}_15' for k in range(605,1201,10)]
  X=[s[k] for k in keys]
  L,ft,R,g,phi,v,tphi,P,gap,c,ct=np.vstack(X).T
  under=(R-ft)*v;angle=ft*v+P
  print(mode,m,'max cone excess',np.max(ft-R),'normal FB rms um',1e6*np.mean(phi**2)**.5,'neg gap rms um',1e6*np.mean(np.minimum(g,0)**2)**.5,'tfb um',1e6*np.mean(tphi**2)**.5,'dissipation W',gap.sum()/60,'under',under.sum()/60,'angle',angle.sum()/60,'positive power W',P.clip(min=0).sum()/60)
  a=np.array([[np.sqrt(np.mean(x[:,4]**2)),np.sqrt(np.mean(x[:,6]**2)),x[:,8].sum()] for x in X])
  if m=='native':base=a
  print('worse than native frames',np.sum(a>base,axis=0))
