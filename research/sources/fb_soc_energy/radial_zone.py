import numpy as np,csv
from pathlib import Path
root=Path('radial_check')
with open(root/'zones.csv','w') as f:
 w=csv.writer(f);w.writerow('solver first last zone mass_kg effective_radial_N effective_torque_Nm elastic_N ball_N floor_N layer_N self_N'.split())
 for tag in ('pcg100','fblinear','fbclip','pcg8'):
  d=np.load(root/(tag+'_settled.npz'));forces=d['forces'][:,:,:,:2].astype(float);m=d['mass'].astype(float)
  x=d['trial'][600:1200,:,:2].astype(float);r=np.linalg.norm(x,axis=2)
  err=forces[:,:,0]-forces[:,:,1:6].sum(2)
  radial=(err*x).sum(2)/r.clip(1.e-10);torque=x[:,:,0]*err[:,:,1]-x[:,:,1]*err[:,:,0]
  total=(forces*x[:,:,None,:]).sum(3)/r[:,:,None].clip(1.e-10)
  a=np.linalg.norm(forces[:,:,2:6],axis=3)>1.e-7
  labels=np.where(a[:,:,0],0,np.where(a[:,:,1],1,np.where(a[:,:,2:].any(2),2,3)))
  for l,h in [(601,800),(801,900),(851,900),(901,1000),(1001,1050),(801,1050),(601,900)]:
   for j,zone in enumerate(['sphere','ground','cloth','free']):
    b=slice(l-601,h-600);mask=labels[b]==j
    def mean(v):return (v[b]*mask).sum(1).mean()
    w.writerow([tag,l,h,zone,(mask*m).sum(1).mean(),mean(radial),mean(torque),*[mean(total[:,:,k]) for k in range(1,6)]])
  del forces,x,total
