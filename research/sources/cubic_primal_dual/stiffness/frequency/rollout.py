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
 from enjade.common.fields import Field
 inv=view(o.integration.integers)[0,Field.fb_inverse].view(torch.float32)
 print(tag,'inverse',inv.item(),'width',p.fb_width,flush=True)
 def packet():
  rows=view(h.rows)[0,:int(status[0,1])].long();rows=rows[rows>=0]
  pkt=view(o.assembly.contact_inputs)[0,rows]
  ids=pkt[:,:4].contiguous().view(torch.int32).long();wt=pkt[:,4:8]
  lam=view(h.state)[0,rows]
  data=view(h.data)[0].T[rows]
  hi=torch.where(wt!=0,ids,-1).amax(1)
  pick=(hi>=n).float()+(hi>=n+2562).float()
  norm=lam[:,4:7]
  y=(trial[ids.clamp_min(0)]*wt[:,:,None]).sum(1)
  dep=data[:,15]-(y*norm).sum(1)
  damp=data[:,13]
  inc=(norm*lam[:,:3]).sum(1).clamp_min(0.)
  rho=view(o.contact.compliance).reshape(-1)[rows]*inv
  fn=(pkt[:,8:11]*norm).sum(1)
  H=pkt[:,11:17][:,[0,1,2,1,3,4,2,4,5]].view(-1,3,3)
  K=(norm*(H@norm[:,:,None]).squeeze(-1)).sum(1)
  ns=((y-data[:,:3])*norm).sum(1)
  return torch.stack([pick,dep,inc,rho,lam[:,7],fn,K,damp,ns],1)
 root=dest/'late_match'
 header=view(o.integration.integers)[0]
 if tag!='fb':
  assert [Field.cubic_cloth,Field.cubic_sphere,Field.sphere_start]==[15,16,17]
  assert not header[15:18].any() and not header[21].item() and n==13005 and len(trial)==n+len(body[0])
 def set_pair(a,b,c):
  if tag!='fb':
   header[15:17].view(torch.float32).copy_(torch.tensor([a,b],device='cuda',dtype=torch.float32))
   header[17]=n
   header[21].view(torch.float32).fill_(c)
 be=state.backend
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
 root=dest/'frequency'
 if tag=='matched':set_pair(1.6e8,1.e9,1.25e8)
 elif tag=='soft':set_pair(5.e5,5.e5,5.e5)
 else:assert tag=='fb'
 fork=Fork()
 def rms(t):return t.double().norm()/n**.5
 def actual():
  free.force_only()
  rows=view(h.rows)[0,:int(status[0,1])].long();rows=rows[rows>=0]
  pkt=view(o.assembly.contact_inputs)[0,rows]
  ids=pkt[:,:4].contiguous().view(torch.int32).long();wt=pkt[:,4:8].double()
  good=(ids>=0)&(ids<n)&(wt!=0)
  lam=view(h.state)[0,rows,:3].double()
  def calc(f):
   a=-free.r[:n].double()
   a.index_add_(0,ids[good],(wt[:,:,None]*f.double()[:,None])[good])
   return a
  checkdiff=rms(calc(pkt[:,8:11])-rhs)
  assert checkdiff<2e-6, (float(checkdiff),float(rms(rhs)),float(rms(calc(pkt[:,8:11]))))
  return calc(lam)
 def valid():
  assert not status[0,2].item() and not diag.any().item() and state.result[0].item() and rhs.isfinite().all()
 from enjade.model.data import TransitionPhase
 def evaluate():
  for stage in o.states[TransitionPhase.TRIAL_BIND]:stage()
  be.evaluate_native(o,first=0,refresh=False)
  dx,_=net(gradient=-state.force(),history=state.hist,pinned=state.mask,graph=state.graph)
  return rhs.clone(),dx[0]
 reset(605);step();step()
 evaluate()
 graph=torch.cuda.CUDAGraph()
 with gpu._suspend_capture_gc(),torch.cuda.graph(graph,stream=torch.cuda.current_stream()):step()
 probegraph=torch.cuda.CUDAGraph()
 with gpu._suspend_capture_gc(),torch.cuda.graph(probegraph,stream=torch.cuda.current_stream()):
  vector,disp=evaluate()
 # DCT-II waves on each material plane, identical phase on all 5 layers.
 xx=torch.arange(51,device='cuda',dtype=torch.double)+.5
 modes={}
 for r in (0,1,2,4,8,12,16,24,32,40,48,50,51):
  wave=torch.cos(xx*min(r,50)*np.pi/51)
  for ax in ([0] if r in (0,51) else [0,1]):
   s=wave[:,None]*wave[None,:] if r==51 else (wave[:,None] if ax==0 else wave[None,:]).expand(51,51)
   modes[r,ax]=s.flatten().repeat(5)[:,None]
 # Include true rigid infinitesimal rotation and opposite layer translations.
 modes[-1,0]=torch.ones_like(modes[0,0])
 modes[-2,0]=torch.tensor([1.,-1.,1.,-1.,1.],device='cuda').repeat_interleave(2601)[:,None]
 result=[]
 for k in range(615,int(os.getenv('END','1200')),20):
  reset(k)
  for _ in range(14):graph.replay()
  valid()
  fork.copy()
  origin=trial[:n].clone()
  rot=origin.double().clone()
  rot[:,0]=-origin[:,1];rot[:,1]=origin[:,0];rot[:,2]=0
  vert=torch.zeros_like(rot);vert[:,2]=1
  alt=modes[-2,0]*vert
  tests={'noise':vert,'rotation':rot,'adjacent':alt,'checker':vert*modes[51,0]}
  for m in range(5):
   shape=torch.cos((torch.arange(5,device='cuda',dtype=torch.double)+.5)*np.pi*m/5)
   tests[f'layer{m}']=shape.repeat_interleave(2601)[:,None]*vert
  for mode,s in tests.items():
   u=s/rms(s);pert=(1.e-6*u).float()
   if mode=='noise':pert.zero_()
   branches=[]
   for sign in [-1,1]:
    fork.copy(True)
    assert torch.equal(origin,trial[:n])
    trial[:n].copy_(origin+sign*pert)
    probegraph.replay()
    trace=[]
    for j in range(16):
     if j:graph.replay();valid()
     trace.append((trial[:n].double(),rhs.double()))
    branches.append(trace)
   for j,(low,high) in enumerate(zip(*branches)):
    diff=(high[0]-low[0])*.5e6
    projected=(diff*u).sum()/n
    off=diff-projected*u
    diff_rhs=(high[1]-low[1])*.5e3
    result.append((k,mode,j,torch.stack([rms(diff),projected,rms(off),rms(diff_rhs),rms(high[1])*1e3,rms(low[1])*1e3])))
  fork.copy(True)
  if k%100==15:print(tag,k,flush=True)
 vals=torch.stack([r[-1] for r in result]).cpu().tolist()
 with open(root/f'{tag}_rollout.csv','w') as f:
  wr=csv.writer(f);wr.writerow('frame mode j total projection other dg rhs_plus rhs_minus'.split())
  for a,b in zip(result,vals):wr.writerow([*a[:-1],*b])
if __name__=='__main__':
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):run(sys.argv[1])
