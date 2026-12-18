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
assert job.startswith('hard')==('hard_src' in nedo.__file__)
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
import csv
case=sys.argv[5]
rows=[]
with open(here/'eval'/f'{job}_trace_{case}.csv','w') as f:
 wr=csv.writer(f)
 wr.writerow(['frame','max_coord','abs_speed','max_edge_ratio','gap_min_mm','nf','peak_grad','peak_dx','max_scale','yvmin','yvmax'])
 for k in range(1,end+1):
  u=Control(bodies[k-1],bodies[k])
  if case.startswith('direct'):
   w.prepare(s,u)
   planes=s.body_contact
   for j in range(15):
    result=w.iterate(s,u,compute_energy=False)
    w.accept(s,result)
   w.finish(s)
  else:
   w.step_many(s,[u],compute_last_energy=k%60==0)
   planes=w.iteration_graph.body
  xx=s.positions
  g=((xx[:,None]-planes.collision_points)*planes.collision_normals).sum(-1)
  v=torch.stack([xx.abs().max(),s.velocity.norm(dim=-1).max(),m.edge_ratios(xx).max(),g.min()*1e3,(~xx.isfinite()).sum().float(),s.history.last_gradient.abs().max(),s.history.last_update.abs().max(),s.history.log_scale.exp().max(),xx[:,1].min(),xx[:,1].max()]).tolist()
  wr.writerow([k,*v])
  if k%30==0:print(k,v,flush=True)
  if v[4] or v[0]>2 or v[1]>1e3:
   print('failure',k,v,flush=True);break
