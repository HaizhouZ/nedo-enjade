import numpy as np,csv,sys
from pathlib import Path
out=Path('linear500k')
seed=np.load('rollout/settled.npz')
pcg=np.load('rollout/PCG5x8_settled.npz')
mass=pcg['mass'].astype(float)
def spin(z):return np.rad2deg(np.unwrap(np.angle((z*z[:1].conj()).sum(-1)),axis=0))
body=np.load('../long_fb/full.npz')['body'][600:,:2562]
angle=spin(body[...,0].astype(float)-1j*body[...,2])
def torque(x,f):return ((x[...,0]*f[...,1]-x[...,1]*f[...,0])*mass).sum(1)
def measure(tag,path):
 d=np.load(path);err=str(d['error']);last=len(d['stats'])-(err!='null')
 print(tag,'last',last,'error',err)
 assert np.array_equal(mass,d['mass'])
 q=d['q'][599:last].astype(float)
 np.testing.assert_array_equal(q[0],seed['q'][:len(mass)])
 t=d['trial'][599:last].astype(float);t[0]=q[0]
 z=t.reshape(-1,5,2601,3)
 a=spin(z[...,0]+1j*z[...,1])[1:]
 m=d['metrics'][600:last,-1].astype(float)
 f=m[:,0,1];fv=m[:,0,5];power=m[:,0,9]
 vel0=np.concatenate([seed['v'][None,:len(mass)],300*np.diff(q[:-1],axis=0)])
 inertia=torque(t[1:],300*(300*(t[1:]-q[:-1])-vel0))
 external=m[:,0,8]+m[:,1,8]
 v=d['stats'][600:last,1];ms=d['ms'][600:last]
 assert np.isfinite(a).all() and np.isfinite(m).all()
 np.savetxt(out/(tag+'_trajectory.csv'),np.c_[np.arange(601,last+1),angle[1:last-599],a,a.mean(1),f,fv,power,external,inertia,v,ms],delimiter=',',header='frame,sphere_deg,layer1,layer2,layer3,layer4,layer5,mean_deg,load_N,load_times_slip_W,friction_power_W,external_Nm,inertia_Nm,max_speed_m_s,ms',comments='')
 for start,end in [(601,1133),(601,1200),(1201,1800)]:
  if end>last:continue
  s=slice(start-601,end-600)
  res=[tag,start,end,angle[end-600],a[s][-1].mean(),f[s].mean(),fv[s].sum()/f[s].sum(),100*(.6*fv[s]+power[s]).sum()/(.6*fv[s].sum()),np.mean(abs(external[s]-inertia[s])),v[s].max(),np.median(ms[s])]
  print(*res,'layers',a[s][-1].round(3))
  wr.writerow(res)
with open(out/'pcg100_summary.csv','w') as f:
 wr=csv.writer(f);wr.writerow('model first last sphere_deg cloth_deg mean_load_N load_weighted_slip_m_s signed_gap_pct torque_mae_Nm max_speed_m_s median_ms'.split())
 for tag,path in [('pcg8','rollout/PCG5x8_settled.npz'),('pcg100','../contact3/rollout/PCG5x100_settled.npz')]:
  measure(tag,path)
  x=np.loadtxt(out/(tag+'_trajectory.csv'),delimiter=',',skiprows=1)[:600]
  print('mean ms from frame602',x[1:,-1].mean(),'absolute gap pct',100*np.abs(.6*x[:,9]+x[:,10]).sum()/(.6*x[:,9].sum()))
