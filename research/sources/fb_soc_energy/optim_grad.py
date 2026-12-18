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
 pcg=kind=='pcg'
 cfg=SimulationCfg(dt=1/300,sweeps=1)
 cfg.solver.inner=8;cfg.solver.linesearch=True;cfg.solver.hybrid_dat_coordinates='auto'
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
  from direction_ls2 import NativeSearch
  net=LearnedOptimizer().cuda().eval()
  net.load_state_dict(torch.load('train/weights_500000.pt',map_location='cpu',weights_only=True)['network'])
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
 ls=state.search
 old=ls.__class__.__call__
 from training.enjade_matrix import apply_cloth_matrix_views
 hist=view(o.pcg.history)
 def inspect(self,full):
  self.bnet=state.force()[0].clone()
  self.raw=full[0].clone()
  self.pos=trial.clone()
  self.rc=status[0,1].clone()
  self.rows=view(h.rows)[0].clone()
  self.st=view(h.state)[0].clone()
  self.offset=view(h.data)[0,15].clone()
  return old(self,full)
 ls.__class__.__call__=inspect
 import csv
 ff=open('optimprobe/steps.csv','w',buffering=1);ww=csv.writer(ff)
 fh=open('optimprobe/contacts.csv','w',buffering=1);wc=csv.writer(fh)
 wc.writerow('frame outer group count positive forcepositive weight goodweight dot norm2 gap2'.split())
 names=[name for name,_ in net.named_parameters()]
 groups=[[i for i,name in enumerate(names) if name.startswith(prefix)] for prefix in ('direction_head','scale_head')]
 groups+=[[i for i in range(len(names)) if i not in groups[0]+groups[1]],list(range(len(names)))]
 ww.writerow('frame outer alpha mismatch cosPCG cosForce cosExtra normG normF normExtra logScaleGrad increase towardPCG hardcount'.split()+[a+'_'+b for a in ['dir','scale','trunk','all'] for b in ['norm','pcg','hard','watch']])
 def dot(a,b):return (a*b).sum()
 def length(a):return a.norm().clamp_min(1.e-25)
 def cos(a,b):return dot(a,b)/(length(a)*length(b))
 def step():
  hh=fb.History(*(t.clone() for t in (state.hist.last_gradient,state.hist.last_update,state.hist.log_scale)))
  state.step(False)
  _,gv,_,_,_,rv=state.local.score(state,state.force())
  a=ls.accepted[:n];b=ls.lsp[:n];e=b-a
  descent=-gv[0];force=-rv[0]
  rows=ls.rows.long()
  valid=(torch.arange(len(rows),device='cuda')<ls.rc)&(rows>=0)
  rows=rows.clamp_min(0)
  z=ls.orig[0,rows];ids=z[:,:4].contiguous().view(torch.int32).long()
  w=z[:,4:8];no=ls.st[rows,4:7]
  idx=ids.clamp(0,len(trial)-1)
  def normal(y):return ((y[idx]*w[:,:,None]).sum(1)*no).sum(1)
  g=normal(ls.pos)-ls.offset[rows]
  A=normal(ls.accepted);B=normal(ls.lsp)
  pad=lambda t:torch.nn.functional.pad(t,(0,0,0,len(trial)-n))
  G=normal(pad(descent));F=normal(pad(force))
  watch=(ids[:,0]==1937)&(ids[:,1]==2140)&(ids[:,2]==2141)&(ids[:,3]==2192)&valid
  hard=(-g-.0001).relu()
  need=(hard-A).relu()
  mask=valid&(hard>1e-5)&(need>1.e-6)
  def jt(y):
   vector=(w[:,:,None]*(no*y[:,None])[:,None,:]).reshape(-1,3)
   return torch.zeros_like(trial).index_add_(0,idx.flatten(),vector)[:n]
  geo=jt(torch.where(mask,need,0.))
  focus=jt(watch.float())
  vals=[ls.stats[0,0],cos(descent,e),cos(force,e),cos(descent-force,e),length(descent),length(force),length(descent-force),dot(gv[0],a),cos(descent,a),cos(e,a),mask.sum()]
  with torch.enable_grad():
   dx,_,leaves=fb.sample_step(net,-ls.bnet[None],hh,state.mask,state.graph)
   err=(dx[0]-ls.raw[:n]).abs().max()
   def backward(v):
    return torch.autograd.grad(dx,leaves,grad_outputs=v[None],retain_graph=True)
   grads=[backward(v) for v in (descent,e,geo,focus)]
  vals.insert(1,err)
  ls.rows4=torch.stack([torch.cat([r[i].flatten() for i in groups[-1]]) for r in grads])
  for gr in groups:
   vs=[torch.cat([r[i].flatten() for i in gr]) for r in grads]
   vals.extend([vs[0].norm(),*[cos(vs[0],v) for v in vs[1:]]])
  ls.vals=torch.stack(vals)
  hi=torch.where(w!=0,ids,-1).amax(1);lo=torch.where(w!=0,ids,99999).amin(1)
  group=torch.where(hi>=n+2562,1,torch.where(hi>=n,0,torch.where(hi//2601!=lo//2601,2,3)))
  vv=torch.stack([torch.ones_like(A),G>0,F>0,need**2,(G>0)*need**2,G*need,G*G,need**2],1)
  ls.mets=torch.stack([torch.where(m[:,None],vv,0.).sum(0) for m in [mask&(group==i) for i in range(4)]+[watch]])
  ls.point=torch.stack([torch.where(watch,t,0.).sum() for t in [hard,A,B,G,F]])
 fw=open('optimprobe/watch.csv','w',buffering=1);wp=csv.writer(fw)
 wp.writerow('outer hard nedo pcg negative_grad force'.split())
 def report(k,j):
  torch.save(ls.rows4.cpu(),f'optimprobe/{k}_{j}.pt')
  ww.writerow([k,j,*ls.vals.tolist()])
  for i,t in enumerate(ls.mets.tolist()):wc.writerow([k,j,i,*t])
  if k==805:wp.writerow([j,*ls.point.tolist()])
 for k in [805]+[i for i in range(605,1196,10) if i!=805]:
  pause_if_requested(torch.cuda.synchronize)
  if k==805:
   reset(605);step();step()
   graph=torch.cuda.CUDAGraph()
   with gpu._suspend_capture_gc(),torch.cuda.graph(graph,stream=torch.cuda.current_stream()):step()
  reset(k)
  for j in range(1,16):
   graph.replay()
   assert not status[0,2].item() and not diag.any().item() and state.result[0].item()
   report(k,j)
  print(k,flush=True)
if __name__=='__main__':
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):run(sys.argv[1])
