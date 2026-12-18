from evaluate import *
from sphere import z,q,v,x,n,zup,body
from enjade import SimulationCfg
from enjade.common.fields import Field
from bulk import Free
import arena
bodies=zup(np.load('../long_fb/full.npz')['body'])
saved=np.load('rollout/PCG5x8_settled.npz')['q']
view=torch.from_dlpack
@torch.no_grad()
def run(kind):
 pcg=kind.startswith('pcg')
 cfg=SimulationCfg(dt=1/300,sweeps=1)
 cfg.solver.inner=100 if kind=='pcg100' else 8;cfg.solver.linesearch=True;cfg.solver.hybrid_dat_coordinates='auto'
 area=arena.Area()
 with area:probe=Probe(clip,300,p.margin,gap=p.gap,fb_width=p.fb_width,material=ShellMaterial(thickness=th,young=E,density=400.,bending_modulus=D),stiffness=p.stiffness,friction=p.friction,check_assembly=pcg,hybrid_dat='auto',cold_reseed=True,quadratic=True,solver_cfg=cfg)
 w,o=probe.world,probe.owner
 seed=np.load('rollout/settled.npz')
 w.set_kinematics(seed['q'],seed['v']);w.set_targets(np.concatenate([x,bodies[601]]))
 h=o.contact.history
 status=view(o.integration.status);diag=view(o.assembly.data.diagnostic)
 trial=view(o.integration.trial).view(-1,3)
 I=view(o.integration.integers)[0];S=view(o.integration.scalars)[0]
 mass=S[int(I[Field.particle_mass]):][:n,None]
 inertia=S[int(I[Field.inertia]):][:3*n].view(n,3)
 if pcg:
  free=Free(o)
  def step():
   o.solve_outer();o.prepare_outer(0)
 else:
  from native_ls import NativeSearch
  if kind=='linear':
   import linear_input
   linear_input.activate()
  net=LearnedOptimizer().cuda().eval()
  net.load_state_dict(torch.load(('linear500k' if kind=='linear' else 'train')+'/weights_500000.pt',map_location='cpu',weights_only=True)['network'])
  net.forward=torch.compile(net.forward,fullgraph=True,dynamic=False,options={'triton.cudagraphs':False})
  state=fb.WorldBatch([AcceptedSample('sphere',p,{'frame':0},probe)],net,1)
  state.search=NativeSearch(o,probe)
  op=state.local.contacts[o];free=op.free
  def step():state.step(False)
 def snapshot():
  free()
  rows=view(h.rows)[0,:int(status[0,1])].long();rows=rows[rows>=0]
  pkt=view(o.assembly.contact_inputs)[0,rows]
  ids=pkt[:,:4].contiguous().view(torch.int32).long();wt=pkt[:,4:8]
  st=view(h.state)[0,rows];lam=st[:,:3].double()
  hi=torch.where(wt!=0,ids,-1).amax(1)
  lo=torch.where((wt!=0)&(ids>=0),ids,99999).amin(1)
  group=torch.where(hi>=n+2562,1,torch.where(hi>=n,0,torch.where(hi//2601!=lo//2601,2,3)))
  valid=(ids>=0)&(ids<n)&(wt!=0)
  ix=(group[:,None]*n+ids)[valid]
  forces=torch.zeros((4*n,3),device='cuda',dtype=torch.double)
  forces.index_add_(0,ix,(lam[:,None]*wt[:,:,None])[valid])
  forces=forces.view(4,n,3)
  inc=torch.zeros(4*n,device='cuda',dtype=torch.double)
  inc.index_add_(0,ix,(lam.norm(dim=1)[:,None]*wt.abs())[valid])
  applied=forces.sum(0)-free.r[:n].double()
  if not pcg:torch.testing.assert_close(applied,op.rhs[:n].double(),atol=2e-4,rtol=1e-4)
  inert=(trial[:n]-inertia)*mass*90000
  return torch.cat([trial[:n],applied,inert,inert-free.r[:n],*forces,inc.view(4,n).T],dim=1).float().cpu().numpy()
 def reset(k):
  X=np.concatenate([saved[k-2],bodies[k-1]]);Y=np.concatenate([saved[k-3],bodies[k-2]])
  clip.state=X,(X-Y)*300,np.concatenate([x,bodies[k]])
  if pcg:view(o.pcg.history).zero_()
  probe.prepare(k)
  if not pcg:state.prepare([0],[0])
 import csv
 frames=list(range(605,1201,10))
 ref=torch.zeros_like(trial[:n])
 if not pcg:refs=np.load('segmented/pcg100.npy')
 data=[]
 def dot(a,b):return (a*b).sum()
 def cos(a,b):return dot(a,b)/(a.norm()*b.norm()).clamp_min(1e-24)
 def modes():
  t=trial[:n].double()
  rot=torch.stack((-t[:,1],t[:,0],t[:,0]*0),1)
  rad=torch.nn.functional.normalize(torch.stack((t[:,0],t[:,1],t[:,0]*0),1),dim=1)
  return rot,rad
 def dyn(f):
  rot,rad=modes()
  inert=(trial[:n]-inertia)*mass*90000
  return [f.norm()/n**.5,dot(f,rot),dot(f,rad),dot(inert,rot),dot(inert,rad)]
 def neural():
  nonlocal stats
  hh=fb.History(*(t.clone() for t in (state.hist.last_gradient,state.hist.last_update,state.hist.log_scale)))
  pre=state.force().clone()
  before=trial[:n].clone()
  step()
  _,gg,_,_,_,rr=state.local.score(state,state.force())
  f=-rr[0];d=-gg[0];rot,rad=modes()
  diff=ref-trial[:n]
  alpha=state.search.stats[0,0]
  vals=dyn(f)+[alpha,d.norm()/n**.5,cos(d,f),dot(d,rot),dot(d,rad),cos(d,diff),cos(f,diff),diff.norm()/n**.5,dot(diff*mass*90000,rot),dot(diff*mass*90000,rad)]
  with torch.enable_grad():
   dx,_,leaves=fb.sample_step(net,-pre,hh,state.mask,state.graph)
   def back(v):
    return torch.cat([a.flatten() for a in torch.autograd.grad(dx,leaves,grad_outputs=v.float()[None],retain_graph=True)])
   gd=back(d)
   vals+=[gd.norm(),cos(gd,back(f)),cos(gd,back(diff)),cos(gd,back(rot*mass)),cos(gd,back(rad*mass)),(dx[0]*alpha-(trial[:n]-before)).abs().max()]
  stats=torch.stack(vals)
 stats=None
 ff=open('segmented/'+kind+'.csv','w',buffering=1);wr=csv.writer(ff)
 wr.writerow(('frame outer rms torque radial It Ir'+('' if pcg else ' alpha grms cosF gt gr cosDiff cosFdiff diff dt dr pnorm pF pDiff pt pr err')).split())
 reset(605)
 fn=step if pcg else neural
 fn();fn()
 graph=torch.cuda.CUDAGraph()
 with gpu._suspend_capture_gc(),torch.cuda.graph(graph,stream=torch.cuda.current_stream()):fn()
 for i,k in enumerate(frames):
  pause_if_requested(torch.cuda.synchronize)
  reset(k)
  if not pcg:ref.copy_(torch.as_tensor(refs[i],device='cuda'))
  if i==0:print(kind,k,trial[:n].double().sum().item(),status.tolist())
  for j in range(1,6 if pcg else 16):
   graph.replay()
   if pcg:
    a=snapshot()
    vals=torch.stack(dyn(torch.as_tensor(a[:,3:6],device='cuda'))).tolist()
   else:vals=stats.tolist()
   assert not status[0,2].item() and not diag.any().item() and (pcg or state.result[0].item()) and np.isfinite(vals).all(),(k,j,status.tolist(),vals)
   wr.writerow([k,j,*vals])
  data.append(trial[:n].cpu().numpy().copy())
  if i%10==0:print(k,vals)
 np.save('segmented/'+kind+'.npy',data)
if __name__=='__main__':
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):run(sys.argv[1])
