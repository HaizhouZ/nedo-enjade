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
 root=dest/'isolate'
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
 from training.enjade_cloth_gradient import refresh_cloth_force
 root=dest/'law'
 curve=view(o.contact.curve)[0]
 table=curve[4:].view(-1,4)
 C=view(o.assembly.contact_inputs)[0]
 S=view(h.state)[0]
 reset(605);step();step()
 graph=torch.cuda.CUDAGraph()
 with gpu._suspend_capture_gc(),torch.cuda.graph(graph,stream=torch.cuda.current_stream()):step()
 original=be.evaluate_native
 def active():
  rows=view(h.rows)[0,:int(status[0,1])].long()
  rows=rows[rows>=0]
  keys=view(h.keys)[0,:2].T[rows].long()
  return rows,keys[:,0]*(2**32)+(keys[:,1]%(2**32))
 def evaluate(owner,*,first,refresh=True):
  if refresh:refresh_cloth_force(owner,first)
  rows,keys=active()
  index=torch.searchsorted(ident,keys).clamp_max(len(ident)-1)
  table[rows,0]=torch.where(ident[index]==keys,refs[index],0.)
  original(owner,first=first,refresh=False)
 def validate_curve():
  rows,keys=active()
  ref,load,depth,inc=table[rows].double().T
  z=packet()
  rho=z[:,3].double()
  wt=z[:,4].double()
  a=torch.where(z[:,0]==0,1.6e8,torch.where(z[:,0]==1,1.e9,1.25e8)).double()
  valid=(ref>0)&(rho>0)&(wt>.01)
  # Recover physical compression from the implicit equation, independently check the GPU constitutive law.
  y=(depth+rho*(inc-load)).clamp_min(0.)
  raw=a*y*y
  valid=valid&(raw>0)
  ref=ref[valid];raw=raw[valid];y=y[valid]
  t=raw/ref
  phase=curve[1].double()*(t-1)
  b=curve[0].double()
  inside=t<2
  expected=raw+torch.where(inside,ref*b/curve[1].double()*(1.-torch.cos(phase)),0.)
  tangent=2*a[valid]*y*torch.where(inside,1+b*phase.sin(),1.)
  K=wt[valid]*tangent/(1+rho[valid]*tangent)
  ef=(load[valid]-expected).norm()/expected.norm()
  ek=(K-z[valid,6].double()).norm()/K.norm()
  coef=a[valid];q=rho[valid]
  U=(depth+rho*inc)[valid]
  base_y=2*U/(1+(1+4*q*coef*U).sqrt())
  kb=2*coef*base_y/(1+2*q*coef*base_y)
  fb=coef*base_y.square()
  dk=(K-kb*wt[valid]).norm()/(kb*wt[valid]).norm()
  df=(load[valid]-fb).norm()/fb.norm()
  return [float(ef),float(ek),len(t),int(inside.sum()),float(dk),float(df)]
 stop=int(os.getenv('END','1200'))
 result=[]
 for k in range(615,stop,20):
  be.evaluate_native=original;curve.zero_()
  reset(k)
  for _ in range(14):graph.replay()
  valid()
  rows0,keys0=active()
  assert len(keys0.unique())==len(keys0)
  ident,index=keys0.sort()
  loads=table[rows0,1].clone()
  refs=torch.where(loads>1.e-6,loads,0.)[index]
  init=C[rows0,8:17].clone()
  common=rhs.clone()
  assert refs.sum()>0
  fork.copy()
  be.evaluate_native=evaluate
  for seq,(m,beta) in enumerate([(1,0.),(1,-.3),(1,.3),(2,-.3),(2,.3),(4,-.3),(4,.3),(8,-.3),(8,.3),(1,0.)]):
   fork.copy(True)
   curve[0]=beta;curve[1]=2*np.pi*m
   evaluate(o,first=0,refresh=False)
   err=(C[rows0,8:17]-init).abs().max()
   assert err==0,(k,m,beta,float(err))
   assert rms(rhs-common)<2e-6
   rhs.copy_(common)  # reuse identical sum order after verifying equal packets
   for i in range(1,17):
    step();valid()
    if i==1:
     if not seq:base=[v.clone() for v in (state.hist.last_update,trial,S)]
     assert torch.equal(base[0],state.hist.last_update) and torch.equal(base[1],trial)
     # Contact ordering can change, compare actual force balance separately.
    if i in [1,2,4,8,12,16]:
     check=validate_curve()
     result.append([k,seq,m,beta,i,float(rms(rhs)*1000),float(rms(actual())*1000),float(rms(state.hist.last_update)*1e6),float(err),*check])
  if k%100==15:print(k,len(result),np.max(np.array(result)[:,9:11],axis=0),flush=True)
 with open(root/(os.getenv('PREFIX','')+'laws.csv'),'w') as f:
  wr=csv.writer(f)
  wr.writerow('frame seq m beta step rhs applied dx start_diff F_check K_check count inside dk df'.split())
  wr.writerows(result)
if __name__=='__main__':
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):run(sys.argv[1])
