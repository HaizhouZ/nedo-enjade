"""Local replay of official infer.py. Insert diagnostics in process, leaving the checkout untouched."""
from infer import *
from nedo.nn.fused import FusedOptimizer
from nedo.solver import graph as sg
from nedo.state import History
import gc,os,sys,inspect,textwrap,math
out=Path(__file__).resolve().parent
root=out.parent
os.chdir(os.environ['O'])
torch.set_grad_enabled(False)
device=resolve_device()
torch.cuda.set_per_process_memory_fraction(.09)
plan,c,scene=load_plan_and_scene(Path('examples/configs/sphere.yaml'),device)
assert c.material.friction==c.material.cloth_friction==.6 and c.physics.dt==1/300 and c.solver.iterations==15
control=os.environ.get('EXPERIMENT','')
if control=='frictionless_cloth':
 c=replace(c,material=replace(c.material,cloth_friction=0.))
if control=='five':
 c=replace(c,solver=replace(c.solver,iterations=5))
if control:
 assert all(x.endswith(':'+control) for x in sys.argv[1:])
else:
 assert all(x.partition(':')[2] in ('trace','plain','live_only','sat_only','all_drive','no_drive','reset','reset_vectors','reset_scale') for x in sys.argv[1:])
geo=np.load(root/'../long_fb/full.npz')
np.testing.assert_array_equal(scene.positions.cpu().numpy(),geo['x'])
np.testing.assert_array_equal(scene.faces.cpu().numpy(),geo['f'])
np.testing.assert_array_equal(scene.body_faces.cpu().numpy(),geo['b'])
perm,inv=reorder_scene(scene)
m=ModelBuilder(scene.rest,scene.faces,pinned=scene.pin_mask,stitches=(scene.stitch_indices,scene.stitch_ratios)).build(c.material,c.physics,filter_rings=c.solver.filter_rings)
bodies=torch.stack([scene.body_at(k/300.) for k in range(1201)])
np.testing.assert_allclose(bodies.cpu().numpy(),geo['body'][:1201],atol=1e-6)
assert not m.pinned.any()
def native(a):return torch.stack([a[...,0],a[...,2],-a[...,1]],-1)
def zup(a):return torch.stack([a[...,0],-a[...,2],a[...,1]],-1)
seed=np.load(root/'rollout/settled.npz')
def load(key):return native(torch.as_tensor(seed[key],device=device)[:13005])[perm].contiguous()

# Capture each actual accepted proposal and its inputs at the original CUDA graph iteration index.
original=sg.IterationGraph.iteration
code=textwrap.dedent(inspect.getsource(original))
def patch(src,a,b):
 assert src.count(a)==1
 return src.replace(a,b)
def modify(ig):
 body=ig.body
 hist=ig.state.history
 if mode=='no_drive':
  dis=body.collision_displacement.clone()
  dis[:,sphere].zero_()
  body=replace(body,collision_displacement=dis)
 if mode in ['reset','reset_scale','reset_vectors']:
  first=ig.status[0]==0
  g,d,l=hist.last_gradient,hist.last_update,hist.log_scale
  if mode!='reset_scale':
   g,d=torch.where(first,0.,g),torch.where(first,0.,d)
  if mode!='reset_vectors':
   l=torch.where(first,math.log(ig.solver.network.initial_scale),l)
  hist=History(g,d,l)
 return body,hist
def observe(ig,g,u,h,prop):
 if mode!='trace':return
 idx=ig.status[:1].long().clamp(0,14)
 st=ig.state
 items=[g,st.history.last_gradient[0],st.history.last_update[0],st.candidate,u[0],prop-st.candidate]
 for dest,y in zip(buf,items):
  dest.index_copy_(0,idx,y[None])
 logs.index_copy_(0,idx,torch.cat([st.history.log_scale,h.log_scale],1))
 if ig.body is not None:
  for dst,y in zip(ct,(ig.body.collision_points,ig.body.collision_normals,ig.body.collision_displacement)):
   dst.copy_(y[:,sphere])
src=patch(code,'    gradient = self.energy.gradient(', '    thisbody,thishistory=modify(self)\n    gradient = self.energy.gradient(')
src=patch(src,'        self.body,','        thisbody,')
src=patch(src,'        history=state.history,','        history=thishistory,')
src=patch(src,'    arrays = [','    observe(self,gradient,update,history,proposal)\n    arrays = [')
# Dynamic ablation: select vertices at the current, unmodified trial.
# Keep all gaps, normals, cloth friction and ground movement as in the original.
# When a sphere vertex is muted, friction still resists the cloth's own displacement.
if_branch="""    if condition in ('live_only','sat_only','all_drive'):
        rho = gradient.square().mean().sqrt().clamp_min(1e-30)
        in_slope = 1 - (gradient/(10*rho)).tanh().square()
        out_slope = 1 - (update[0]/history.log_scale.exp()[0]).square()
        sat = ((in_slope < 0.02) | (out_slope < 0.02)).any(-1,keepdim=True)
        selected = (~sat if condition=='live_only' else sat if condition=='sat_only' else torch.ones_like(sat))
        movement=thisbody.collision_displacement.clone()
        movement[:,sphere_id] *= selected
        filtered=replace(thisbody,collision_displacement=movement)
        gradient=self.energy.gradient(current,state.inertial,state.positions,filtered,cloth_pairs=self.pairs,pair_counts=self.pair_counts,body_stiffness=self.body_stiffness,cloth_stiffness=self.cloth_stiffness)
        update,history=self.network(gradient=gradient[None],history=thishistory,pinned=solver.model.pinned,graph=solver.graph)
"""
src=patch(src,'    proposal = solver.constrain(',if_branch+'    proposal = solver.constrain(')
env=dict(vars(sg),modify=modify,observe=observe)
exec(compile(src,'<instrumented IterationGraph.iteration>','exec'),env)
buf=torch.empty(6,15,len(m.rest),3,device=device)
ct=torch.empty(3,len(m.rest),3,device=device)
logs=torch.empty(15,2,3,device=device)
def run(date,condition):
 global mode,sphere
 mode=condition
 sg.IterationGraph.iteration=original if mode in ('plain','frictionless_cloth','five') else env['iteration']
 weights=inference_weights(load_checkpoint(Path('checkpoints/2026-12-'+date+'.pt')))
 net=LearnedOptimizer(**weights['config']['network']).to(device).eval()
 net.load_state_dict(weights['network'])
 w=Solver(m,net,scene.body_faces,config=c.solver,prescribe_pins=scene.prescribe_before_step)
 w.energy=with_scene_constraints(w.energy,scene,plan)
 assert isinstance(w.inference_network(), FusedOptimizer)
 sphere,=[j for j,part in enumerate(w.body_query.components) if int(part.max())<2562]
 env.update(condition=mode,sphere_id=sphere)
 s=State(load('q'),load('v'))
 q=torch.empty((601,*s.positions.shape),device=device);q[0].copy_(s.positions)
 path=out/(date+'_'+mode)
 path.mkdir(exist_ok=True)
 print('begin',date,mode,'cap',w.max_log_scale,flush=True)
 if mode=='trace':
  torch.save(dict(perm=perm,inv=inv,mass=m.vertex_mass,neighbors=w.graph.neighbors,ptr=w.graph.row_ptr,config=weights['config']['network']),path/'info.pt')
 for k in range(601,1201):
  u=Control(bodies[k-1],bodies[k])
  tap=mode=='trace' and (k-605)%10==0
  if tap:logs.fill_(float('nan'))
  w.step_many(s,[u],compute_last_energy=k%60==0)
  q[k-600].copy_(s.positions)
  if tap:
   assert torch.isfinite(logs).all()
   assert torch.equal(buf[3,-1]+buf[5,-1],s.positions) or (buf[3,-1]+buf[5,-1]-s.positions).abs().max()<1e-7
   torch.save(dict(buf=buf.cpu(),ct=ct.cpu(),logs=logs.cpu(),prev=q[k-601].cpu()),path/f'{k}.pt')
  if not torch.isfinite(s.positions).all().item():raise RuntimeError((k,'nonfinite'))
 xyz=zup(q[:,inv]).cpu().numpy()
 v=xyz[...,0].astype(float)+1j*xyz[...,1]
 v=v.reshape(-1,5,2601)
 phi=np.rad2deg(np.unwrap(np.angle((v*v[:1].conj()).sum(-1)),axis=0))
 ref=np.load(root/'rollout'/('official'+date+'_settled.npz'))['positions'][:601]
 assert np.array_equal(xyz[0],ref[0])
 stats=dict(checkpoint=date,run=mode,iterations=c.solver.iterations,cloth_friction=c.material.cloth_friction,angle=phi[-1].mean(),layers=phi[-1].tolist(),max_ref_m=float(np.abs(xyz-ref).max()),vertices=len(m.rest))
 (path/'summary.json').write_text(json.dumps(stats,indent=2))
 np.savez(path/'motion.npz',phi=phi,xyz=xyz)
 print(stats,flush=True)
for combo in sys.argv[1:]:
 run(*combo.split(':'));gc.collect();torch.cuda.empty_cache()
