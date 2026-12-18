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
 if tag not in ('fb','normal'):
  assert [Field.cubic_cloth,Field.cubic_sphere,Field.sphere_start]==[15,16,17]
  assert not header[15:18].any() and not header[21].item() and n==13005 and len(trial)==n+len(body[0])
 def set_pair(a,b,c):
  if tag not in ('fb','normal'):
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
 root=dest/'isolate'
 if tag=='matched':set_pair(1.6e8,1.e9,1.25e8)
 elif tag=='soft':set_pair(5.e5,5.e5,5.e5)
 else:assert tag in ('fb','normal')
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
 reset(605);step();step()
 graph=torch.cuda.CUDAGraph()
 with gpu._suspend_capture_gc(),torch.cuda.graph(graph,stream=torch.cuda.current_stream()):step()
 C=view(o.assembly.contact_inputs)[0]
 S=view(h.state)[0]
 def norm(a):return a.double().norm()
 def slotdata():
  rows=view(h.rows)[0,:int(status[0,1])].long();rows=rows[rows>=0]
  nn=S[rows,4:7].double()
  nn=nn/nn.norm(dim=1,keepdim=True).clamp_min(1.e-20)
  x,y,z=nn.T
  nnT=torch.stack([x*x,x*y,x*z,y*y,y*z,z*z],dim=1)
  V=nnT*nnT.new_tensor([1,2,2,1,2,1])
  return rows,nnT,V

 arm=os.environ['ARM']
 assert arm in ['force','normalK','joint','full']
 def evaluate(scale):
  header[Field.normal_inverse].view(torch.float32).fill_(1./scale)
  for stage in o.states[TransitionPhase.TRIAL_BIND]:stage()
  be.evaluate_native(o,first=0,refresh=False)
 def modulate(sign,eps):
  rows,B,V=slotdata()
  base=C[rows,8:17].clone()
  F,A=base[:,:3],base[:,3:]
  K=(A.double()*V).sum(1)
  original_rhs=rhs.clone()
  if sign==0:return torch.stack([K.square().mean().sqrt(),norm(K)*0,norm(K)*0])
  evaluate(100*(1+eps*sign))
  other=C[rows,8:17].clone()
  header[Field.normal_inverse].view(torch.float32).fill_(.01)
  assert torch.equal(rows,slotdata()[0])
  dH=other[:,3:].double()-A.double()
  dK=(dH*V).sum(1)
  if arm!='full':
   if arm=='force':C[rows,11:17]=A
   else:C[rows,11:17]=(A.double()+dK[:,None]*B).float()
  if arm=='normalK':
   C[rows,8:11]=F
   rhs.copy_(original_rhs)
  else:
   assert torch.equal(C[rows,8:11],other[:,:3])
  if arm=='force':assert torch.equal(C[rows,11:17],A)
  change=C[rows,11:17].double()-A.double()
  expected=dH if arm=='full' else (dK[:,None]*B if arm!='force' else torch.zeros_like(change))
  return torch.stack([K.square().mean().sqrt(),norm(change-expected)/norm(K),norm(change-expected)/norm(K)])
 start=int(os.getenv('START','14'));amp=float(os.getenv('AMP','.25'))
 stop=int(os.getenv('END','1200'))
 records=[];checks=[]
 for k in range(615,stop,20):
  reset(k)
  for j in range(start):graph.replay()
  valid()
  fork.copy()
  before=rhs.clone();pos=trial.clone();lam=S.clone()
  zero=None
  for period,phase in [(0,0),(0,1),(0,-1)]+[(p,s) for p in [16,8,4,2] for s in (1,-1)]+[(0,2)]:
   fork.copy(True)
   assert torch.equal(trial,pos) and torch.equal(rhs,before) and torch.equal(S,lam)
   for i in range(20):
    sign=phase*(1-2*((i//(period//2))%2)) if period else (phase if phase!=2 else 0)
    if i>=16:sign=0
    init=rhs.clone()
    check=modulate(sign,amp)
    if arm=="normalK":assert torch.equal(init,rhs)
    graph.replay()
    valid()
    now=actual()
    dx=state.hist.last_update[0]
    if i==0:
     if zero is None:zero=[v.clone() for v in (dx,trial,rhs,now)]
     if arm=="normalK":assert torch.equal(zero[0],dx) and torch.equal(zero[1],trial)
     checks.append((k,period,phase,sign,torch.stack([rms(dx-zero[0])*1.e6,rms(trial-zero[1])*1.e6,rms(rhs-zero[2])*1000,rms(now-zero[3])*1000])))
    records.append((k,period,phase,i+1,sign,torch.cat([check,torch.stack([rms(init)*1000,rms(dx)*1e6,rms(rhs)*1000,rms(now)*1000])])))
  if k%100==15:print(k,len(records),flush=True)
 for suffix,items,cols in [('time',records,'frame period phase iteration sign k_before k_error leakage pre_rhs dx rhs applied'),('check',checks,'frame period phase sign dx_diff trial_diff rhs_diff applied_diff')]:
  values=torch.stack([r[-1] for r in items]).cpu().numpy()
  assert np.isfinite(values).all()
  if suffix=='time':assert values[:,1:3].max()<2e-6
  with open(root/('split_'+arm+'_'+suffix+'.csv'),'w') as file:
   wr=csv.writer(file);wr.writerow(cols.split())
   for row,val in zip(items,values):wr.writerow([*row[:-1],*val])
if __name__=='__main__':
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):run(sys.argv[1])
