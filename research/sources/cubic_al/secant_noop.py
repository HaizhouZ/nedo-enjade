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
  net.load_state_dict(torch.load(f'train/weights_{tag}.pt',map_location='cpu',weights_only=True)['network'])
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
 outdir=Path('eval/secant');outdir.mkdir(exist_ok=True)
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
  assert check<2e-6+1e-6*rms(rhs),check
  return rms(scatter(lam[:,:3]))
 def features(g,gh,dh,s):
  return node_features(gradient=g,history=History(gh,dh,s),pinned=state.mask)[0][:,:,3:6]
 def validate():
  assert not status[0,2].item() and not diag.any().item() and torch.isfinite(rhs).all()
 def fixed():
  be.evaluate_native(o,first=0,refresh=False)
  validate()
  return -state.force().clone()
 def dp(u,v):return (u.double()*v.double()).sum().item()
 # Scratch re-evaluations leave the physical state intact via Fork.restore.
 slots=view(h.numeric_slots)
 def capture_eval():
  slots[0,-1].zero_()
  be.evaluate_native(o,first=0,refresh=False)
 capture_eval()
 doublecheck=torch.cuda.CUDAGraph()
 with gpu._suspend_capture_gc(),torch.cuda.graph(doublecheck,stream=torch.cuda.current_stream()):capture_eval()
 def evaluation():
  doublecheck.replay();validate()
  return -state.force().clone()
 def run_path(k,mode,wr):
  nonlocal early,now
  reset(k)
  wr.writerow([k,0,res()*1000,rms(rhs)*1000,'ok'])
  start=15 if mode.endswith('_late') else 1
  how=mode.split('_')[0]
  for j in range(1,41):
   change=how not in ('raw','repeat') and start<=j<50
   if change:
    x0=trial.clone()
    if how!='fixed':
     if j==start:early.copy()
     rows0,keys0,st0=get()
   graph.replay()
   if not state.result[0].item() or status[0,2].item() or diag.any().item() or not torch.isfinite(rhs).all():
    wr.writerow([k,j,'','','failed']);return
   if j in (1,5,10,15,20,30,50):
    wr.writerow([k,j,res()*1000,rms(rhs)*1000,'ok'])
   if not change:continue
   prev=state.hist.last_gradient
   ref=prev.clone();cur=rhs.clone();x1=trial.clone()
   now.copy()
   if how in ('fixed','noop'):
    trial.copy_(x0)
    new=evaluation()
    if how=="noop":new=ref
   else:
    rows1,keys1,st1=get()
    early.copy(True)
    assert torch.equal(trial,x0) and torch.equal(-state.force(),ref)
    sk,idx=torch.sort(keys1)
    loc=torch.searchsorted(sk,keys0).clamp_max(len(sk)-1);pick=idx[loc]
    n0=st0[:,4:7];n1=st1[pick,4:7]
    persist=(sk[loc]==keys0)&((n0*n1).sum(-1)>.5)
    p0=(st0[:,:3]*n0).sum(-1).clamp_min(0.)
    p1=(st1[pick,:3]*n1).sum(-1).clamp_min(0.)
    if how=='both':
     t=st1[pick,:3]-p1[:,None]*n1
     v=p1[:,None]*n0+t-(t*n0).sum(-1,keepdim=True)*n0
    else:v=st0[:,:3]+(p1-p0)[:,None]*n0
    view(h.state)[0,rows0[persist],:3]=v[persist]
    new=evaluation()
    if how=="noop":new=ref
   now.copy(True)
   assert torch.equal(rhs,cur) and torch.equal(trial,x1) and torch.equal(prev,ref)
   if how=='half':new=torch.lerp(ref,new,.5)
   if how=='opposite':new=2*ref-new
   if how=='shuffled':new=ref+(new-ref).roll(319,1)
   prev.copy_(new)
   early,now=now,early
 for method in os.getenv('ARMS','raw,normal,fixed,both,repeat').split(','):
  with open(outdir/f'path_{tag}_{method}.csv','w',buffering=1) as f:
   wr=csv.writer(f);wr.writerow('frame j R rhs status'.split())
   for k in range(615,int(os.environ.get('END_FRAME','1200')),20):
    run_path(k,method,wr)
    if k%200==15:print(method,k,flush=True)
  print(method,'done',flush=True)
if __name__=='__main__':
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):run(sys.argv[1])
