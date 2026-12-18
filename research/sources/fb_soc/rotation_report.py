import numpy as np
from pathlib import Path
for tag in ['../contact3/rollout/fb15_settled','rollout/PCG5x8_settled','../fb_multisecant/eval/210k/fbmultisecant_settled','eval/fbsoc_settled']:
 d=np.load(tag+'.npz')
 print(tag,len(d['stats']),str(d['error']))
 if len(d['stats'])<1200:continue
 q=d['trial'][599:].reshape(-1,5,2601,3)
 q[0]=d['q'][599].reshape(5,2601,3)
 z=q[...,0].astype(float)+1j*q[...,1]
 phi=np.rad2deg(np.unwrap(np.angle((z*z[:1].conj()).sum(-1)),axis=0))
 m=d['metrics'][600:1200,-1,0].astype(float).sum(0)
 print('end spin',phi[600].round(2),phi[600].mean(),'final',phi[-1].round(2),phi[-1].mean(),'slip',m[5]/m[1],'load',m[1]/600,'gap %',100*(.6*m[5]+m[9])/(.6*m[5]),flush=True)
 np.savetxt('eval/'+Path(tag).name+'.csv',np.c_[np.arange(600,600+len(q)),phi,phi.mean(1)],delimiter=',',header='frame,inner,L2,L3,L4,outer,mean',comments='')
