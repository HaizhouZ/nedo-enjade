import sys,os,json,time
from pathlib import Path
import numpy as np,torch
from infer import *
import nedo
torch.set_grad_enabled(False)
here=Path(__file__).resolve().parent
os.chdir(os.environ['O'])
device=resolve_device()
torch.cuda.set_per_process_memory_fraction(.13)
plan,c,scene=load_plan_and_scene(Path('examples/configs/sphere.yaml'),device)
assert c.material.friction==c.material.cloth_friction==.6 and c.physics.dt==1/300 and c.solver.iterations==15
perm,inv=reorder_scene(scene)
m=ModelBuilder(scene.rest,scene.faces,pinned=scene.pin_mask,stitches=(scene.stitch_indices,scene.stitch_ratios)).build(c.material,c.physics,filter_rings=c.solver.filter_rings)
assert not m.pinned.any()
bodies=torch.stack([scene.body_at(k/300.) for k in range(1801)])
def native(a):return torch.stack([a[...,0],a[...,2],-a[...,1]],-1)
def zup(a):return torch.stack([a[...,0],-a[...,2],a[...,1]],-1)
seed=np.load(here.parent/'contact3/rollout/settled.npz')
job=sys.argv[1]
step=int(sys.argv[2]);start=int(sys.argv[3]);end=int(sys.argv[4])
assert job.startswith('hard')==('margin_src' in nedo.__file__)
ck=here/job/'run'/f'weights_{step:06d}.pt'
weights=inference_weights(load_checkpoint(ck))
net=LearnedOptimizer(**weights['config']['network']).to(device).eval()
net.load_state_dict(weights['network'])
w=Solver(m,net,scene.body_faces,config=c.solver,prescribe_pins=scene.prescribe_before_step)
w.energy=with_scene_constraints(w.energy,scene,plan)
if start==600:
 def load(key):return native(torch.as_tensor(seed[key],device=device)[:13005])[perm].contiguous()
 s=State(load('q'),load('v'))
else:
 assert start==0
 s=State(scene.positions.clone(),scene.velocity.clone())
q=torch.empty((end-start+1,*s.positions.shape),device=device)
q[0].copy_(s.positions)
folder=here/'eval'
folder.mkdir(exist_ok=True)
tag=f'{job}_{step}_spin{start}_{end}'
tag+=os.environ.get("SUFFIX","")
error=None
for k in range(start+1,end+1):
 u=Control(bodies[k-1],bodies[k])
 w.step_many(s,[u],compute_last_energy=k%60==0)
 q[k-start].copy_(s.positions)
 if k%30==0 or k==end:
  a=q[max(1,k-start-29):k-start+1]
  bad=(~torch.isfinite(a).all((1,2)))|(a.abs().amax((1,2))>2.)
  if bad.any():
   error=start+max(1,k-start-29)+int(bad.nonzero()[0].item())
   break
  if k%300==0:print(tag,k,'edge_ratio',m.edge_ratios(s.positions).max().item(),flush=True)
last=error-1 if error else end
info=dict(job=job,step=step,start=start,end=end,failed_frame=error,last=last)
if last>600:
 xyz=zup(q[600-start:last-start+1,inv]).cpu().numpy()
 v=(xyz[...,0].astype(float)+1j*xyz[...,1]).reshape(-1,5,2601)
 phi=np.rad2deg(np.unwrap(np.angle((v*v[:1].conj()).sum(-1)),axis=0))
 np.savez(folder/(tag+'.npz'),angle_deg=phi,frame=np.arange(600,last+1))
 if last>=1200:
  info.update(angle=float(phi[600].mean()),layers=phi[600].tolist())
 if last==1800:info.update(end_angle=float(phi[-1].mean()))
print(info,flush=True)
(folder/(tag+'.json')).write_text(json.dumps(info,indent=2))
