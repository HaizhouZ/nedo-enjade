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
import csv,warp as wp
from yielding import pause_if_requested
from nedo.energy.contact import contact_potential,friction_work
@wp.kernel(enable_backward=False)
def sphere_term(x:wp.array(dtype=wp.vec3),prev:wp.array(dtype=wp.vec3),pts:wp.array2d(dtype=wp.vec3),ns:wp.array2d(dtype=wp.vec3),moves:wp.array2d(dtype=wp.vec3),i:int,r:float,K:float,mu:float,eps:float,load:wp.array(dtype=float),force:wp.array(dtype=wp.vec3),u:wp.array(dtype=wp.vec3)):
 j=wp.tid()
 N=ns[j,i]
 val,L=contact_potential(wp.dot(x[j]-pts[j,i],N),r,K)
 rel=x[j]-prev[j]-moves[j,i]
 work,g=friction_work(rel,N,mu*L,eps)
 load[j]=L
 force[j]=-g
 u[j]=rel-wp.dot(rel,N)*N
saved=np.load(root/'rollout/PCG5x8_settled.npz')['q']
bodies=torch.tensor(geo['body'],device=device)
P=c.physics;mu=c.material.friction
print('params',P,flush=True)
for date in ['05','08']:
 weights=inference_weights(load_checkpoint(Path('checkpoints/2026-12-'+date+'.pt')))
 net=LearnedOptimizer(**weights['config']['network']).to(device).eval()
 net.load_state_dict(weights['network'])
 w=Solver(m,net,scene.body_faces,config=c.solver,prescribe_pins=scene.prescribe_before_step)
 w.energy=with_scene_constraints(w.energy,scene,plan)
 i,=[i for i,part in enumerate(w.body_query.components) if int(part.max())<2562]
 stats=[]
 for k in range(605,1201,10):
  pause_if_requested(torch.cuda.synchronize)
  a=native(torch.tensor(saved[k-2],device=device))[perm].contiguous()
  v=native(torch.tensor((saved[k-2]-saved[k-3])*300,device=device))[perm].contiguous()
  np.testing.assert_array_equal(zup(a[inv]).cpu().numpy(),saved[k-2])
  s=State(a,v,frame=k-1);u=Control(bodies[k-1],bodies[k]);w.prepare(s,u)
  y=s.body_contact
  load=torch.empty_like(a[:,0]).contiguous();force=torch.empty_like(a);du=torch.empty_like(a)
  def vec(x):return wp.from_torch(x,dtype=wp.vec3)
  fixed=[vec(a),vec(y.collision_points),vec(y.collision_normals),vec(y.collision_displacement),i,P.body_contact_radius,P.body_contact_stiffness,mu,P.friction_eps*P.dt,wp.from_torch(load),vec(force),vec(du)]
  for j in range(1,16):
   w.accept(s,w.iterate(s,u,compute_energy=False))
   wp.launch(sphere_term,dim=len(a),inputs=[vec(s.candidate),*fixed],stream=wp.stream_from_torch(torch.cuda.current_stream()))
   speed=du.double().norm(dim=1)/P.dt
   cap=mu*load.double()*speed
   direct=cap+(force.double()*du.double()).sum(1)/P.dt
   stable=cap*(1-speed/P.friction_eps).clamp_min(0).square()
   stats.append(torch.stack([stable.sum(),cap.sum(),direct.sum(),load.double().sum(),((load>0)&(speed<P.friction_eps)).sum(),(load>0).sum(),s.candidate.abs().max()]))
  if k%100==5:print(date,k,flush=True)
 z=torch.stack(stats).cpu().numpy()
 assert np.isfinite(z).all() and (z[:,1]>0).all()
 print(date,'max fraction discrepancy',np.max(abs(z[:,0]-z[:,2])/z[:,1]),'min cap',z[:,1].min(),'max x',z[:,-1].max(),flush=True)
 with open(root/f'fixed60/official{date}.csv','w') as f:
  cw=csv.writer(f);cw.writerow('frame iteration deficit_W max_power_W fraction direct_deficit_W load_N smoothed_count loaded_count max_coord'.split())
  for l,r in enumerate(z):cw.writerow([605+10*(l//15),1+l%15,r[0],r[1],r[0]/r[1],*r[2:]])
