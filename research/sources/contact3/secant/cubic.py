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
from yielding import requested
def ball(s):
 x=s.candidate;y=s.body_contact;n=y.collision_normals[:,i]
 gap=dot(x-y.collision_points[:,i],n)
 dep=(P.body_contact_radius-gap).relu()
 load=P.body_contact_stiffness/P.body_contact_radius*dep.square()
 d=x-s.positions-y.collision_displacement[:,i]
 t=d-dot(d,n)*n;r=norm(t);a=(r/(P.friction_eps*P.dt)).clamp_max(1)
 ft=load*M.friction*a*(2-a)*t/r.clamp_min(1e-30)
 return dep[:,0]>0,ft-dot(ft,n)*n-load*n,contact(n,gap,d,P.body_contact_radius,P.body_contact_stiffness,M.friction)
def action(sys,step):
 A,H,G,ix,C=sys
 v=mul(A.double(),step)
 for idx,K in ((F,H),(B,G),(ix,C)):
  z=mul(K.double(),step[idx].reshape(len(idx),-1))
  v.index_add_(0,idx.flatten(),z.reshape(-1,3))
 return v
s=State(scene.positions.clone(),scene.velocity.clone())
for k in range(1,1201):
 if requested():raise SystemExit(75)
 u=ctl(k-1)
 if k>600 and k%5==0:
  a=State(s.positions.clone(),s.velocity.clone(),s.previous_velocity.clone(),s.history.clone(),frame=k-1)
  w.prepare(a,u)
  for j in range(1,16):
   inp=w.network_inputs(a,a.candidate)
   dx,his=w.network_update(inp)
   if j in (1,5,15):
    g=inp['gradient'][0].clone();x=a.candidate.double().clone()
    sys0=system(a);m0,f0,K=ball(a)
   w.accept(a,w.evaluate_update(a,u,dx,his,compute_energy=False))
   if j in (1,5,15):
    step=a.candidate.double()-x;hv=action(sys0,step)
    y=grad(a).double()-g.double()
    m1,f1,_=ball(a)
    np.savez(out/f'c{k}_{j}.npz',s=step.cpu().numpy(),y=y.cpu().numpy(),hv=hv.cpu().numpy(),mask=(m0|m1).cpu().numpy(),fy=(f1.double()-f0).cpu().numpy(),fh=mul(K.double(),step).cpu().numpy(),raw=dx[0].cpu().numpy())
 w.step_many(s,[u],compute_last_energy=False)
 if k%150==0:print(k,flush=True)
