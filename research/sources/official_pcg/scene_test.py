from infer import *
import os,copy
root=Path(__file__).resolve().parent
torch.set_grad_enabled(False)
device=resolve_device()
torch.cuda.set_per_process_memory_fraction(.16)
plan,c,scene=load_plan_and_scene(Path('examples/configs/sphere.yaml'),device)
reorder_scene(scene)
m=ModelBuilder(scene.rest,scene.faces,pinned=scene.pin_mask).build(c.material,c.physics,filter_rings=c.solver.filter_rings)
def net(date):
 w=inference_weights(load_checkpoint(Path('checkpoints/2026-12-'+date+'.pt')))
 n=LearnedOptimizer(**w['config']['network']).to(device).eval()
 n.load_state_dict(w['network']);return n
w=Solver(m,net('05'),scene.body_faces,config=c.solver)
def ctl(k):return Control(scene.body_at(k*c.physics.dt),scene.body_at((k+1)*c.physics.dt))
def grad(s):return w.network_inputs(s,s.candidate)['gradient'][0]
def rms(g):return g.square().mean().sqrt().item()
def load(k):
 s=torch.load(root/f'{k}.pt',map_location=device,weights_only=False)
 w.prepare(s,ctl(k));return s
frames=[60,180,540,720,930,1140]
if __name__=='__main__':
 s=State(scene.positions.clone(),scene.velocity.clone())
 print(len(m.rest),c)
 for k in frames:
  while s.frame<k:
   j=s.frame
   w.step_many(s,[ctl(i) for i in range(j,min(j+10,k))],compute_last_energy=False)
   assert s.frame>j
  snap=State(s.positions.clone(),s.velocity.clone(),s.previous_velocity.clone(),s.history.clone(),frame=k)
  torch.save(snap,root/f'{k}.pt')
  a=load(k)
  print(k,rms(grad(a)),[t.numel() for t in a.collision_snapshot.contacts.tensors()],a.body_contact.collision_points.shape)
