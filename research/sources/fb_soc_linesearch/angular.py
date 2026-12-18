import numpy as np
seed=np.load('rollout/settled.npz')
m=np.load('rollout/PCG5x8_settled.npz')['mass'].astype(float)
assert np.array_equal(m,np.load('../fb_soc_schur/eval/fbsoc_settled.npz')['mass'])
def cross(x,y):return ((x[...,0]*y[...,1]-x[...,1]*y[...,0])*m).sum(-1)
for tag,path in [('SOC','eval/rotation_only.npz'),('PCG','rollout/PCG5x8_settled.npz')]:
 d=np.load(path);q=d['q'][599:1133].astype(float);t=d['trial'][600:1133].astype(float);h=1/300
 assert np.array_equal(q[0],seed['q'][:len(m)])
 v=np.diff(q,axis=0)/h
 old=np.concatenate([seed['v'][None,:len(m)],v[:-1]])
 vt=(t-q[:-1])/h
 a=d['metrics'][600:1133,-1].astype(float)
 ball=a[:,0,8];floor=a[:,1,8];net=ball+floor
 L=cross(q[1:],v);L0=cross(q[:-1],old)
 trial=cross(t,vt-old)/h
 actual=cross(q[1:],v-old)/h
 rate=(L-L0)/h
 np.testing.assert_allclose(actual,rate-cross(v,old),atol=1.e-9)
 print(tag,'check v vs saved',abs(np.sqrt((v*v).sum(-1).mean(-1))-d['stats'][600:1133,0]).max())
 print('contact-weighted slip trial/anchor',a[:,0,5:7].sum(0)/a[:,0,1].sum())
 print('start/end L',L0[0],L[-1])
 names='sphere ground external trial_inertia committed_inertia dL_dt external_minus_trial trial_minus_committed rms_mm'.split()
 vals=np.c_[ball,floor,net,trial,actual,rate,net-trial,trial-actual,np.sqrt(((t-q[1:])**2).sum(-1).mean(-1))*1000]
 np.savetxt('eval/angular_'+tag+'.csv',np.c_[np.arange(601,1134),vals,L],delimiter=',',header='frame,'+','.join(names)+',L',comments='')
 for lo,hi in [(0,533),(0,150),(150,300),(300,533)]:
  s=vals[lo:hi];print(lo,hi,'mean',s.mean(0).round(5))
 print('mae',abs(vals).mean(0).round(5),'impulses',(vals[:,:8].sum(0)*h).round(5))
 print('median',np.median(vals,axis=0).round(5),'r',np.corrcoef(net,trial)[0,1])
