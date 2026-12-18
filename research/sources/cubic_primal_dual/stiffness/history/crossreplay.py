import sys
from pathlib import Path
if sys.argv[1]=='fb':
 here=Path.cwd()
 sys.path[:]=[s for s in sys.path if Path(s).resolve()!=here]
 sys.path.insert(0,str(here.parent/'official_fb'))
from evaluate import *
from sphere import z,q,v,x,n,zup,body
from enjade import SimulationCfg
out=Path('rollout')
zz=np.load('../long_fb/full.npz')
for key in ['x','b','f']: assert np.array_equal(z[key],zz[key])
bodies=zup(zz['body'])
import csv,os,arena
from bulk_energy import ClothBulkEnergy
dest=Path.cwd().parent/'cubic_primal_dual/stiffness'
@torch.no_grad()
def run(tag):
 pcg=False
 inner=int(tag) if pcg else 8
 cfg=SimulationCfg(dt=1/300,sweeps=1)
 cfg.solver.inner=inner;cfg.solver.linesearch=pcg;cfg.solver.hybrid_dat_coordinates='auto'
 area=arena.Area()
 requested={}
 def record_alloc(frame,event,value):
  if event=='return' and frame.f_code.co_name=='__init__' and frame.f_code.co_filename==arena.__file__:
   obj=frame.f_locals.get('self')
   if hasattr(obj,'address'):requested[obj.address]=max(requested.get(obj.address,0),obj.nbytes)
 sys.setprofile(record_alloc)
 with area:probe=Probe(clip,300,p.margin,gap=p.gap,fb_width=p.fb_width,material=ShellMaterial(thickness=th,young=E,density=400.,bending_modulus=D),stiffness=p.stiffness,friction=p.friction,check_assembly=pcg,hybrid_dat='auto',cold_reseed=True,quadratic=True,solver_cfg=cfg)
 sys.setprofile(None)
 w,o=probe.world,probe.owner
 seed=np.load(out/'settled.npz')
 w.set_kinematics(seed['q'],seed['v']);w.set_targets(np.concatenate([x,bodies[601]]))
 view=torch.from_dlpack
 status,diag=map(view,(o.integration.status,o.assembly.data.diagnostic))
 trial=view(o.integration.trial).view(-1,3)
 h=o.contact.history
 if pcg:
  rhs=view(o.assembly.data.rhs).view(-1,3)[:n]
  def step():o.solve_outer();o.prepare_outer(0)
 else:
  net=LearnedOptimizer().cuda().eval()
  net.load_state_dict(torch.load('../official_fb/train/weights_500000.pt',map_location='cpu',weights_only=True)['network'])
  state=fb.WorldBatch([AcceptedSample('sphere',p,{'frame':0},probe)],net,1)

  rhs=state.rhs[0][:n]
  def step():state.step(False)
 free=ClothBulkEnergy(o,trial,n)
 saved=np.load('rollout/PCG5x8_settled.npz')['q']
 old=np.load('../nedo-fb-natural-schur-soc-500k/run/rotation/sweep400_500/dist/pcg.npz')
 def reset(k):
  X=np.concatenate([saved[k-2],bodies[k-1]]);Y=np.concatenate([saved[k-3],bodies[k-2]])
  clip.state=X,(X-Y)*300,np.concatenate([x,bodies[k]])
  probe.prepare(k)
  if not pcg:state.prepare([0],[0])
 from nedo.state import History
 from nedo.nn.network import node_features
 outdir=dest/'history'
 be=state.backend
 reset(605);step();step()
 graph=torch.cuda.CUDAGraph()
 with gpu._suspend_capture_gc(),torch.cuda.graph(graph,stream=torch.cuda.current_stream()):step()
 chunks=[(arena.chunks[0].address,(16<<30)-area.left)]+[(v.address,requested[v.address]) for v in arena.scratch.values()]
 print('snapshot MB',sum(size for _,size in chunks)/1e6,flush=True)
 assert 2*sum(size for _,size in chunks)<torch.cuda.mem_get_info()[0]*.5
 ext=[state.hist.last_gradient,state.hist.last_update,state.hist.log_scale,be.outputs[o],*be.enabled]
 class Fork:
  def __init__(self):
   self.buf=[torch.empty(size,device='cuda',dtype=torch.uint8) for _,size in chunks]
   self.ex=[torch.empty_like(v) for v in ext]
  def copy(self,restore=False):
   for (addr,size),buf in zip(chunks,self.buf):
    dst,src=(addr,buf.data_ptr()) if restore else (buf.data_ptr(),addr)
    gpu._cuda(arena.c.cudaMemcpyAsync,dst,src,size,arena.c.cudaMemcpyKind.cudaMemcpyDeviceToDevice,torch.cuda.current_stream().cuda_stream)
   for v,s in zip(ext,self.ex):
    (v if restore else s).copy_(s if restore else v)
 early=Fork();now=Fork()
 def get():
  rows=view(h.rows)[0,:int(status[0,1])].long();rows=rows[rows>=0]
  keys=view(h.keys)[0,:2].T[rows].long()
  key=keys[:,0]*(2**32)+(keys[:,1]%(2**32))
  assert len(key.unique())==len(key)
  return rows,key,view(h.state)[0,rows].clone()
 def rms(a):return float(a.double().norm()/n**.5)
 def cos(a,b):return float(torch.nn.functional.cosine_similarity(a.double().flatten(),b.double().flatten(),dim=0))
 def res():
  free.force_only()
  rows,_,lam=get()
  pkt=view(o.assembly.contact_inputs)[0,rows]
  ids=pkt[:,:4].contiguous().view(torch.int32).long();wt=pkt[:,4:8].double()
  mask=(ids>=0)&(ids<n)&(wt!=0)
  def scatter(f):
   a=-free.r[:n].double()
   a.index_add_(0,ids[mask],(wt[:,:,None]*f.double()[:,None])[mask])
   return a
  check=rms(scatter(pkt[:,8:11])-rhs)
  assert check<2e-6,check
  return rms(scatter(lam[:,:3]))
 def features(g,gh,dh,s):
  return node_features(gradient=g,history=History(gh,dh,s),pinned=state.mask)[0][:,:,3:6]
 def validate():
  assert not status[0,2].item() and not diag.any().item() and torch.isfinite(rhs).all()
 def check(k,j):
  early.copy()
  rows0,keys0,st0=get()
  xprev=trial.clone()
  graph.replay()
  validate()
  now.copy()
  rows1,keys1,st1=get()
  xcur=trial.clone()
  cur=-state.force().clone()
  prev,du,scale=[v.clone() for v in ext[:3]]
  assert rms(xcur[:n]-xprev[:n]-du[0])<2e-8
  orig=res()
  early.copy(True)
  assert torch.equal(trial,xprev) and torch.equal(prev,-state.force())
  sk,ix=torch.sort(keys1)
  loc=torch.searchsorted(sk,keys0).clamp_max(len(sk)-1)
  pick=ix[loc]
  common=(sk[loc]==keys0)&((st0[:,4:7]*st1[pick,4:7]).sum(-1)>.5)
  # Keep old tangent, old normal direction, geometry and coefficients. Transport normal magnitude.
  n0=st0[:,4:7]
  n1=st1[pick,4:7]
  p0=(st0[:,:3]*n0).sum(-1).clamp_min(0.)
  p1=(st1[pick,:3]*n1).sum(-1).clamp_min(0.)
  lam=view(h.state)[0]
  lam[rows0[common],:3]=(st0[:,:3]+(p1-p0)[:,None]*n0)[common]
  be.evaluate_native(o,first=0,refresh=False)
  corrected=-state.force().clone()
  # Counterfactual lag: transport the previous incoming force to the current normal
  # on persistent contacts. Restore the physical state before testing each action.
  now.copy(True)
  pr=rows0[common]
  ix=pick[common]
  active=rows1[ix]
  x0=st0[common,:3];a=n0[common];b=n1[common]
  tangent=x0-(x0*a).sum(-1,keepdim=True)*a
  tangent=tangent-(tangent*b).sum(-1,keepdim=True)*b
  radius=view(h.data)[0].T[active,12]*p0[common]
  tangent=tangent*(radius/tangent.norm(dim=1).clamp_min(1e-20)).clamp_max(1)[:,None]
  lag=p0[common,None]*b+tangent
  def bias():
   view(h.state)[0,active,:3]=torch.lerp(st1[ix,:3],lag,float(os.getenv('LAG','1')))
   be.evaluate_native(o,first=0,refresh=False)
   validate()
   return -state.force().clone()
  delayed=bias()
  def proposal(g,gh):
   return net(gradient=g,history=History(gh,du,scale),pinned=state.mask,graph=state.graph)
  native,ns=proposal(cur,prev)
  stale,ss=proposal(delayed,prev)
  fresh,fs=proposal(cur,corrected)
  def rmsfix(v,d):
   return v*(d.norm()/v.norm().clamp_min(1.e-20))
  def mix(d,a,b):
   return d*(b.log_scale-a.log_scale).exp()
  # No observation from the next step is used in constructing proposals.
  variants={'native':native,'lag':stale,'lag_norm':rmsfix(stale,native),
    'direction_lag':mix(stale,ss,ns),'scale_lag':mix(native,ns,ss),
    'history_norm':rmsfix(fresh,native),'history_dir':mix(fresh,fs,ns),'history_scale':mix(native,ns,fs),
    'no_step':torch.zeros_like(native),'repeat':native}
  results=[]
  for physical in ['real','shifted']:
   for label,d in variants.items():
    if physical=='shifted' and label not in ['native','lag','repeat']:continue
    now.copy(True)
    if physical=='shifted':g=bias()
    else:g=cur
    assert torch.equal(xcur,trial) and torch.equal(-state.force(),g)
    full=torch.zeros_like(trial);full[:n]=d[0]
    be.load_proposal(full[None],torch.ones(1,device='cuda',dtype=torch.bool))
    be.advance(state.stage)
    validate()
    results.append(dict(frame=k,step=j,physical=physical,variant=label,r0=rms(g),current_change=rms(cur-delayed)/rms(cur),dx=rms(d),dx_rel=rms(d-native)/rms(native),dx_cos=cos(d,native),rhs=rms(rhs),applied=res()))
  now.copy(True)
  graph.replay()
  validate()
  return results
 end=int(os.getenv('END_FRAME','1200'))
 results=[]
 for k in range(615,end,20):
  reset(k)
  i=0
  for j in [5,10,15]:
   while i<j-2:graph.replay();i+=1
   a=check(k,j);i+=2;results+=a
  if k%100==15:print(k,[(r['variant'],round(r['rhs']*1e3,3),round(r['applied']*1e3,3)) for r in a],flush=True)
 with open(outdir/(os.getenv('NAME','cross')+'.csv'),'w') as f:
  wr=csv.DictWriter(f,fieldnames=list(results[0]));wr.writeheader();wr.writerows(results)
if __name__=='__main__':
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):run(sys.argv[1])
