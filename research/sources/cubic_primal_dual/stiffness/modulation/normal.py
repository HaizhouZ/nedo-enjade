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
 root=dest/'modulation'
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
 # Apply changes before the forward pass, evaluate and recover with the same setting for the full outer step.
 def control(mult):
  if tag=='normal':
   header[Field.normal_inverse].view(torch.float32).fill_(1./(100.*mult))
   return
  if tag=='fb':
   header[Field.fb_inverse].view(torch.float32).fill_(1./(100.*mult))
  else:
   coeff=(1.6e8,1.e9,1.25e8) if tag=='matched' else (5e5,)*3
   set_pair(*(v*mult for v in coeff))
 def obs():
  for stage in o.states[TransitionPhase.TRIAL_BIND]:stage()
  be.evaluate_native(o,first=0,refresh=False)
  d,_=net(gradient=-state.force(),history=state.hist,pinned=state.mask,graph=state.graph)
  return rhs.clone(),d[0]
 control(1.)
 reset(605);step();step()
 obs()
 graph=torch.cuda.CUDAGraph()
 with gpu._suspend_capture_gc(),torch.cuda.graph(graph,stream=torch.cuda.current_stream()):step()
 lookup=torch.cuda.CUDAGraph()
 with gpu._suspend_capture_gc(),torch.cuda.graph(lookup,stream=torch.cuda.current_stream()):g,d=obs()
 def sample():
  z=packet()
  a=z[(z[:,1]>1.e-6)&(z[:,3]>0)&(z[:,4]>.01)]
  # Normal curvature extracted from the assembled 3x3 packet.
  return a[:,6].double(),a[:,5].double()
 def size(t):return t.double().square().mean().sqrt()
 def cos(u,v):
  return (u.double()*v.double()).sum()/(u.double().norm()*v.double().norm()).clamp_min(1.e-40)
 end=int(os.environ.get('END','1200'))
 start=int(os.environ.get('START','14'))
 outtag=os.getenv('PREFIX','')+tag
 amplitude=float(os.environ.get('AMP','.25'))
 records=[];errs=[]
 for k in range(615,end,20):
  control(1.)
  reset(k)
  for j in range(start):graph.replay()
  valid()
  fork.copy()
  x0=trial.clone();curr=rhs.clone();h0=view(h.state).clone()
  for period,phase in [(0,0),(0,1),(0,-1)]+[(p,s) for p in [16,8,4,2] for s in (1,-1)]+[(0,2)]:
   fork.copy(True)
   assert torch.equal(trial,x0) and torch.equal(view(h.state),h0) and torch.equal(curr,rhs)
   for i in range(16):
    sign=phase*(1-2*((i//(period//2))%2)) if period else (phase if phase!=2 else 0)
    # Compare both material settings at the exact same position and incoming dual state.
    control(1.-amplitude)
    lookup.replay();lo,lf=sample();glo=g.clone();dlo=d.clone()
    control(1.+amplitude)
    lookup.replay();hi,hf=sample();ghi=g.clone();dhi=d.clone()
    assert len(lo)==len(hi) and len(lo)>0
    control(1.+amplitude*sign)
    lookup.replay()
    if i==0 and sign==0:assert rms(curr-g)<1e-6
    xp=trial[:n].clone()
    inp=g.clone()
    pre=actual()
    dnow=d.clone()
    graph.replay()
    valid()
    post=actual()
    err=rms(trial[:n]-xp-dnow)
    errs.append(err)
    change=ghi-glo
    delta=dhi-dlo
    values=torch.stack([size(lo),size(hi),size(hi-lo),size(lf),size(hf),rms(glo)*1000,rms(ghi)*1000,rms(change)*1000,rms(dlo)*1e6,rms(dhi)*1e6,rms(delta)*1e6,cos(change,delta),rms(inp)*1000,rms(pre)*1000,rms(dnow)*1e6,rms(rhs)*1000,rms(post)*1000,err*1e6])
    records.append((k,period,phase,i+1,sign,values))
  if k%100==15:print(k,len(records),float(torch.stack(errs).max()),flush=True)
 vals=torch.stack([r[-1] for r in records]).cpu().numpy()
 assert np.isfinite(vals).all() and vals[:,-1].max()<.05
 with open(root/f'{outtag}.csv','w') as file:
  wr=csv.writer(file)
  wr.writerow('frame period phase iteration sign k_lo k_hi dk force_lo force_hi rhs_lo rhs_hi delta_rhs dx_lo dx_hi delta_dx alignment pre_rhs pre_applied dx post_rhs post_applied err'.split())
  for row,data in zip(records,vals):wr.writerow([*row[:-1],*data])
if __name__=='__main__':
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):run(sys.argv[1])
