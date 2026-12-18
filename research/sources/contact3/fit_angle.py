import numpy as np,sys
for tag in sys.argv[1:]:
 d=np.load('rollout/'+tag+'.npz')
 q=d['trial'][599:].reshape(-1,5,2601,3)
 assert len(q)==1201
 z=q[...,0].astype(float)+1j*q[...,1]
 phi=np.rad2deg(np.unwrap(np.angle((z*z[:1].conj()).sum(-1)),axis=0))
 print(tag,phi[600],phi.mean(1)[[300,600,1200]])
 np.savetxt('overfit/'+tag+'.csv',np.c_[np.arange(600,1801),phi,phi.mean(1)],delimiter=',',header='frame,inner,L2,L3,L4,outer,mean',comments='')
