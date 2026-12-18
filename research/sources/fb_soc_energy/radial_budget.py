import numpy as np,csv,os
from pathlib import Path
root=Path('radial_check')
F=open(root/'per_frame.csv','w');w=csv.writer(F)
names='radius_cm vt vr geometry inertia elastic sphere floor inter self sphere_normal floor_normal unresolved sphere_friction floor_friction torque_sphere torque_floor torque_inertia torque_unresolved L'.split()
w.writerow(['solver','frame',*names])
f2=open(root/'averages.csv','w');wr=csv.writer(f2);wr.writerow(['solver','first','last',*names])
seed=np.load('rollout/settled.npz')
for tag,ref in [('pcg100','../contact3/rollout/PCG5x100_settled.npz'),('fblinear','linear500k/fblinearfast_settled.npz'),('fbclip','linear500k/fbclip_settled.npz'),('pcg8','rollout/PCG5x8_settled.npz')]:
 path=root/(tag+'_settled.npz')
 if not path.exists():continue
 d=np.load(path);assert str(d['error'])=='null'
 m=d['mass'].astype(float);M=m.sum()
 q=d['q'][599:1200,:,:2].astype(float)
 t=d['trial'][600:1200,:,:2].astype(float)
 old=np.load(ref)['trial'][600:1200,:,:2]
 dif=np.sqrt(((old-t)**2).sum(2)@m/M)*1e3
 v=(t-q[:-1])*300
 v0=np.concatenate([seed['v'][None,:len(m),:2],np.diff(q,axis=0)[:-1]*300])
 r=np.linalg.norm(t,axis=2)
 e=t/r.clip(1e-10)[:,:,None]
 e0=q[:-1]/np.linalg.norm(q[:-1],axis=2,keepdims=True).clip(1e-10)
 def mass(x):return x@m/M
 def proj(x):return (e*x).sum(2)
 def cross(x,y):return x[:,:,0]*y[:,:,1]-x[:,:,1]*y[:,:,0]
 forces=d['forces'][:,:,:,:2]
 R=np.array([proj(forces[:,:,j]).sum(1) for j in range(8)])
 extra=R[0]-R[1:6].sum(0)
 torque=np.array([cross(t,forces[:,:,j]).sum(1) for j in range(6)])
 load=d['metrics'][600:1200,-1,:,8].astype(float)
 print(tag,'reference delta mm median/max',np.median(dif),dif.max(),'max torque check',np.max(abs(torque[2:4].T-load[:,:2])),'elastic torque max',abs(torque[1]).max(),'mass',M)
 print('inertial check N',np.mean(abs(R[0]-mass(proj(v-v0))*300*M)))
 geom=mass(((e-e0)*v0).sum(2))*300*M
 data=np.stack([100*mass(r),mass(cross(e,v)),mass(proj(v)),geom,*R,extra,R[2]-R[6],R[3]-R[7],torque[2],torque[3],torque[0],torque[0]-torque[1:].sum(0),cross(t,v)@m],1)
 for k,a in enumerate(data,601):w.writerow([tag,k,*a])
 for l,h in [(601,800),(801,850),(851,900),(901,950),(951,1000),(1001,1050),(1051,1100),(801,900),(901,1000),(801,1050),(601,900),(601,1200)]:
  u=data[l-601:h-600].mean(0);wr.writerow([tag,l,h,*u])
  if (l,h) in [(801,900),(901,1000),(601,900),(1001,1050)]:print(l,h,u.round(3))
 del forces,q,t,v,v0,e,e0,old
