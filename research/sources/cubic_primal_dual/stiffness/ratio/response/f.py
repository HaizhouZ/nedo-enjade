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
 root=dest/'ratio'
 pairs={'fb':(0,0,0),'soft':(5e5,)*3,'matched':(1.6e8,1.e9,1.25e8)}
 if tag in ('scan','verify'):
  pairs={label:tuple(map(float,abc)) for label,*abc in csv.reader(open(root/os.environ['GRID']))}
 else:pairs={tag:pairs[tag]}
 set_pair(*next(iter(pairs.values())))
 reset(605);step();step()
 graph=torch.cuda.CUDAGraph()
 with gpu._suspend_capture_gc(),torch.cuda.graph(graph,stream=torch.cuda.current_stream()):step()
 root=root/'response'
 def normal(dep,l,rho):
  y=rho*l/inv;g=torch.minimum(rho*l,torch.full_like(y,p.fb_width))-dep
  r=(y*y+g*g).sqrt().clamp_min(1e-30)
  a=1-g/r;b=rho/inv*(1-y/r);phi=r-g-y
  den=(1+inv)*b+rho*a.square()
  hard=phi-den*(p.fb_width/rho-l)-a*(p.fb_width-torch.minimum(rho*l,torch.full_like(y,p.fb_width)))>=0
  return a/(den+(~hard)*rho*a)
 def stats(k,j):
  rows=view(h.rows)[0,:int(status[0,1])].long();rows=rows[rows>=0]
  pkt=view(o.assembly.contact_inputs)[0,rows];data=view(h.data)[0].T[rows]
  ids=pkt[:,:4].contiguous().view(torch.int32).long();wt=pkt[:,4:8].double()
  lam=view(h.state)[0,rows].double();norm=lam[:,4:7]
  H=pkt[:,11:17][:,[0,1,2,1,3,4,2,4,5]].double().view(-1,3,3)
  hi=torch.where(wt!=0,ids,-1).amax(1)
  typ=(hi>=n).long()+(hi>=n+2562).long()
  y=(trial[ids.clamp_min(0)]*wt[:,:,None]).sum(1)
  dep=data[:,15]-(y*norm).sum(1)
  inc=(norm*lam[:,:3]).sum(1).clamp_min(0.)
  rho=view(o.contact.compliance).reshape(-1)[rows].double()*inv
  kn=((H@norm[...,None]).squeeze(-1)*norm).sum(1)
  K=lam[:,7]*normal(dep,inc,rho)
  Kz=lam[:,7]*normal(dep,inc*0,rho)
  for t in range(3):
   sel=(typ==t)&(rho>0)&(lam[:,7]>0)
   act=sel&(kn>1e-4)
   if not act.any():continue
   w=wt*((ids<n)&(ids>=0))
   if t==0:w=w*(1-2*((ids//2601)%2))
   proj=(w.sum(1)*norm[:,2]).square()
   z=lambda f:(f[sel]*proj[sel]).sum().item()/217800
   wr.writerow([k,j,t,int(sel.sum()),int(act.sum()),float(data[act,15].median()*1e6),float(data[act,13].max()),float(dep[act].median()*1e6),float(inc[act].median()),float(kn[act].median()),z(kn),z(K),z(Kz),float((K[sel]-kn[sel]).norm()/kn[sel].norm())])
 xyz=[]
 with open(root/'fb.csv','w') as f:
  wr=csv.writer(f);wr.writerow('frame j t candidates active d0_um eta dep_um old K chi rebuilt zero_lambda rel'.split())
  for k in range(615,1200,20):
   reset(k)
   for j in range(16):
    if j:graph.replay();valid()
    xyz.append(trial[:n].clone())
    stats(k,j)
 np.save(root/'fb.npy',torch.stack(xyz).cpu().numpy().reshape(30,16,n,3))
if __name__=='__main__':
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):run(sys.argv[1])
