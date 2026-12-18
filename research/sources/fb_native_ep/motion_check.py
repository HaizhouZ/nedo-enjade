import numpy as np
for path in ['../contact3/rollout/fb15_settled','rollout/PCG5x8_settled','rollout/fbnative_settled','rollout/fbliteral_settled']:
 d=np.load(path+'.npz');y=d['trial'][599:1200].reshape(-1,5,2601,3)
 y[0]=d['q'][599].reshape(5,2601,3)
 z=y[...,0].astype(float)+1j*y[...,1];phi=np.rad2deg(np.unwrap(np.angle((z*z[:1].conj()).sum(-1)),axis=0))
 a=d['metrics'][600:1200,-1,0].astype(float)
 print(path,'inner mean outer',np.round([phi[-1,0],phi[-1].mean(),phi[-1,-1]],1))
 for x in [a,a[:300],a[300:]]:
  m=x.mean(0);print('slip,load,torque,abs,friction power gap',np.round([m[5]/m[1],m[1],m[7],m[13],.6*m[5]+m[9]],5))
