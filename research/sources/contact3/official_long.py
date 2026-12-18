from infer import *
import os,sys,gc
root=Path(__file__).resolve().parent
os.chdir(os.environ['O'])
torch.set_grad_enabled(False)
device=resolve_device()
torch.cuda.set_per_process_memory_fraction(.16)
plan,c,scene=load_plan_and_scene(Path('examples/configs/sphere.yaml'),device)
assert c.material.friction==c.material.cloth_friction==.6 and c.physics.dt==1/300 and c.solver.iterations==15
print(c,flush=True)
geo=np.load(root/'../long_fb/full.npz')
np.testing.assert_array_equal(scene.positions.cpu().numpy(),geo['x'])
np.testing.assert_array_equal(scene.faces.cpu().numpy(),geo['f'])
np.testing.assert_array_equal(scene.body_faces.cpu().numpy(),geo['b'])
perm,inv=reorder_scene(scene)
m=ModelBuilder(scene.rest,scene.faces,pinned=scene.pin_mask,stitches=(scene.stitch_indices,scene.stitch_ratios)).build(c.material,c.physics,filter_rings=c.solver.filter_rings)
bodies=torch.stack([scene.body_at(k/300.) for k in range(1801)])
np.testing.assert_allclose(bodies.cpu().numpy(),geo['body'],atol=1e-6)
def native(a):return torch.stack([a[...,0],a[...,2],-a[...,1]],-1)
def zup(a):return torch.stack([a[...,0],-a[...,2],a[...,1]],-1)
seed=np.load(root/'rollout/settled.npz')
def run(date,settled):
 weights=inference_weights(load_checkpoint(Path('checkpoints/2026-12-'+date+'.pt')))
 net=LearnedOptimizer(**weights['config']['network']).to(device).eval()
 net.load_state_dict(weights['network'])
 w=Solver(m,net,scene.body_faces,config=c.solver,prescribe_pins=scene.prescribe_before_step)
 w.energy=with_scene_constraints(w.energy,scene,plan)
 tag='official'+date+('_settled' if settled else '')
 k0=600 if settled else 0
 if settled:
  def load(key):return native(torch.as_tensor(seed[key],device=device)[:13005])[perm].contiguous()
  s=State(load('q'),load('v'))
 else:s=State(scene.positions.clone(),scene.velocity.clone())
 q=torch.empty((1801-k0,*s.positions.shape),device=device);q[0].copy_(s.positions)
 timings=[];error=None
 for k in range(k0+1,1801):
  u=Control(bodies[k-1],bodies[k])
  torch.cuda.synchronize();timer=time.perf_counter()
  w.step_many(s,[u],compute_last_energy=k%60==0)
  torch.cuda.synchronize();timings.append((time.perf_counter()-timer)*1000)
  q[k-k0].copy_(s.positions)
  if k%150==0 or k==k0+1:
   print(tag,k,'max_edge',m.edge_ratios(s.positions).max().item(),'ms',np.mean(timings[1:] or timings),flush=True)
  if not torch.isfinite(s.positions).all().item():raise RuntimeError((k,'nonfinite'))
 # Re-query the same start geometry and moving body planes as the official body friction term.
 parts=w.body_query.components
 sphere=[i for i,part in enumerate(parts) if int(part.max())<2562]
 print('components',[(int(x.min()),int(x.max())) for x in parts],flush=True)
 assert len(sphere)==1
 i=sphere[0];slip=[]
 for k in range(601,1201):
  prev=q[k-1-k0];cur=q[k-k0]
  z=w.body_query.query(prev,bodies[k],bodies[k-1])
  N=z.collision_normals[:,i];gap=((cur-z.collision_points[:,i])*N).sum(-1)
  load=c.physics.body_contact_stiffness*(c.physics.body_contact_radius-gap).clamp_min(0).square()/c.physics.body_contact_radius
  rel=cur-prev-z.collision_displacement[:,i]
  speed=(rel-(rel*N).sum(-1,keepdim=True)*N).norm(dim=-1)*300
  slip.append(torch.stack([load.sum(),load@speed]))
 slip=torch.stack(slip).cpu().numpy()
 positions=zup(q[:,inv]).cpu().numpy()
 np.savez(root/'rollout'/(tag+'.npz'),positions=positions,slip=slip,ms=timings,start=k0)
 print('END',tag,slip[:,1].sum()/slip[:,0].sum(),flush=True)
for date in sys.argv[1:]:
 for flag in (False,True):
  run(date,flag);gc.collect();torch.cuda.empty_cache()
