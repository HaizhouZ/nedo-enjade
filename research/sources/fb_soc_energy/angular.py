import numpy as np
seed=np.load('rollout/settled.npz')
m=np.load('rollout/PCG5x8_settled.npz')['mass'].astype(float)
assert np.array_equal(m,np.load('../fb_soc_schur/eval/fbsoc_settled.npz')['mass'])
def cross(x,y):return ((x[...,0]*y[...,1]-x[...,1]*y[...,0])*m).sum(-1)
new=np.load('eval/fbenergy_settled.npz')
end=len(new['stats'])-int(str(new['error'])!='null')
assert np.array_equal(m,new['mass'])
for tag,path in [('old','../fb_soc_linesearch/eval/rotation_only.npz'),('new','eval/fbenergy_settled.npz'),('PCG','rollout/PCG5x8_settled.npz')]:
 d=np.load(path);q=d['q'][599:end].astype(float);t=d['trial'][600:end].astype(float);h=1/300
 assert np.array_equal(q[0],seed['q'][:len(m)])
 v=np.diff(q,axis=0)/h
 old=np.concatenate([seed['v'][None,:len(m)],v[:-1]])
 vt=(t-q[:-1])/h
 a=d['metrics'][600:end,-1].astype(float)
 ball=a[:,0,8];floor=a[:,1,8];net=ball+floor
 L=cross(q[1:],v);L0=cross(q[:-1],old)
 trial=cross(t,vt-old)/h
 actual=cross(q[1:],v-old)/h
 rate=(L-L0)/h
 np.testing.assert_allclose(actual,rate-cross(v,old),atol=1.e-9)
 print(tag,'check v vs saved',abs(np.sqrt((v*v).sum(-1).mean(-1))-d['stats'][600:end,0]).max())
 print('contact-weighted slip trial/anchor',a[:,0,5:7].sum(0)/a[:,0,1].sum())
 print('start/end L',L0[0],L[-1])
 names='sphere ground external trial_inertia committed_inertia dL_dt external_minus_trial trial_minus_committed rms_mm'.split()
 vals=np.c_[ball,floor,net,trial,actual,rate,net-trial,trial-actual,np.sqrt(((t-q[1:])**2).sum(-1).mean(-1))*1000]
 np.savetxt('eval/angular_'+tag+'.csv',np.c_[np.arange(601,end+1),vals,L],delimiter=',',header='frame,'+','.join(names)+',L',comments='')
 cap=.6*a[:,0,5];signed=cap+a[:,0,9]
 print(tag,'load slip signed_gap_pct torque_MAE torque_net trial',a[:,0,1].mean(),a[:,0,5].sum()/a[:,0,1].sum(),100*signed.sum()/cap.sum(),abs(net-trial).mean(),net.mean(),trial.mean())
 for lo,hi in [(0,end-600),(0,150),(150,300),(300,end-600)]:
  if lo>=end-600:continue
  s=vals[lo:hi];print(lo,hi,'mean',s.mean(0).round(5))
 print('mae',abs(vals).mean(0).round(5),'impulses',(vals[:,:8].sum(0)*h).round(5))
 print('median',np.median(vals,axis=0).round(5),'r',np.corrcoef(net,trial)[0,1])
