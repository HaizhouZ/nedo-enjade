from pathlib import Path
import os,sys
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent.parent/'official_pcg'))
os.chdir(os.environ['O'])
from stable import *
from yielding import pause_if_requested
assert M.friction==M.cloth_friction==.6 and P.dt==1/300 and c.solver.iterations==15
assert not m.pinned.any()
i,=[i for i,a in enumerate(w.body_query.components) if int(a.max())<2562]
alt=net('08')
def cpu(x):return x.detach().cpu().numpy()
np.savez(out/'mesh.npz',F=cpu(F),B=cpu(B),mass=cpu(m.vertex_mass))
def record(k,j,s,inp,dx):
 x=s.candidate;y=s.body_contact;n=y.collision_normals[:,i]
 gap=dot(x-y.collision_points[:,i],n)
 load=P.body_contact_stiffness/P.body_contact_radius*(P.body_contact_radius-gap).relu().square()
 d=x-s.positions-y.collision_displacement[:,i]
 t=d-dot(d,n)*n;r=norm(t);a=(r/(P.friction_eps*P.dt)).clamp_max(1)
 f=-load*M.friction*a*(2-a)*t/r.clamp_min(1.e-30)
 f=f-dot(f,n)*n
 assert f.norm()>0
 other=dict(inp,gradient=inp['gradient']+f[None])
 delta=dx-w.network_update(other)[0]
 delta8=alt(**inp)[0]-alt(**other)[0]
 A,H,G,ix,C=system(s)
 path=out/'tmp'/f'{k}_{j}.npz'
 np.savez(path.with_suffix('.part.npz'),**{name:cpu(z) for name,z in dict(A=A,H=H,G=G,ix=ix,C=C,x=x,f=f,d5=delta[0],d8=delta8[0],load=load.sum()).items()})
 path.with_suffix('.part.npz').replace(path)
s=State(scene.positions.clone(),scene.velocity.clone())
for k in range(1,1201):
 pause_if_requested(torch.cuda.synchronize)
 u=ctl(k-1)
 if k>600 and k%5==0:
  a=State(s.positions.clone(),s.velocity.clone(),s.previous_velocity.clone(),s.history.clone(),frame=k-1)
  w.prepare(a,u)
  for j in range(1,16):
   inp=w.network_inputs(a,a.candidate)
   dx,his=w.network_update(inp)
   if j in (1,5,15):record(k,j,a,inp,dx)
   w.accept(a,w.evaluate_update(a,u,dx,his,compute_energy=False))
 w.step_many(s,[u],compute_last_energy=False)
 if k%100==0 or k==605:print('sample',k,flush=True)
 if k>600 and k%5==0:
  with open(out/'drift.csv','a') as fp:print(k,(s.positions-a.candidate).square().mean().sqrt().item(),file=fp,sep=',')
