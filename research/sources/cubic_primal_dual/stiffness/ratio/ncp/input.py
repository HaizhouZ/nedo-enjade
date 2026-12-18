import sys
from pathlib import Path
if sys.argv[1]=='fb':
 here=Path.cwd()
 sys.path[:]=[s for s in sys.path if Path(s).resolve() not in (here,Path(__file__).resolve().parent)]
 if sys.argv[2]=='cross':sys.path.insert(0,str(Path(__file__).resolve().parent))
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
 if tag not in ('fb','normal','tangent'):
  assert [Field.cubic_cloth,Field.cubic_sphere,Field.sphere_start]==[15,16,17]
  assert not header[15:18].any() and not header[21].item() and n==13005 and len(trial)==n+len(body[0])
 def set_pair(a,b,c):
  if tag not in ('fb','normal','tangent'):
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
  assert checkdiff<2e-6+1e-6*rms(rhs), (float(checkdiff),float(rms(rhs)),float(rms(calc(pkt[:,8:11]))))
  return calc(lam)
 def valid():
  assert not status[0,2].item() and not diag.any().item() and state.result[0].item() and rhs.isfinite().all()
 root=dest/'ratio'
 def set_level(mult):
  if tag=='fb':inv.fill_(1./(100.*mult))
  elif tag=='normal':header[Field.normal_inverse].view(torch.float32).fill_(1./(100.*mult))
  elif tag=='tangent':
   inv.fill_(1./(100.*mult));header[Field.normal_inverse].view(torch.float32).fill_(1./100)
  else:set_pair(*([5e5*mult]*3))
 folder=Path(__file__).resolve().parent
 cross=sys.argv[2]=='cross'
 import enjade
 print(enjade.__file__,flush=True)
 assert (folder in Path(enjade.__file__).parents)==cross
 law=header[Field.contact_normal_form]
 assert abs(int(law))==2
 sign=int(law)//2
 assert not cross
 obs=torch.zeros_like(rhs)
 class Inject:
  initial_scale=net.initial_scale
  def __call__(self,gradient,history,**kw):
   return net(gradient=-obs[None],history=history,**kw)
 state.net=Inject()
 reset(605);obs.copy_(rhs);step();obs.copy_(rhs);step()
 graph=torch.cuda.CUDAGraph()
 with gpu._suspend_capture_gc(),torch.cuda.graph(graph,stream=torch.cuda.current_stream()):step()
 result=state.result
 def reeval():be.evaluate_native(o,first=0,refresh=False)
 reeval()
 ev=torch.cuda.CUDAGraph()
 with gpu._suspend_capture_gc(),torch.cuda.graph(ev,stream=torch.cuda.current_stream()):reeval()
 for sc in [50,100]:
  set_level(sc/100.)
  for name in ['min','recovered','same','min_late']:
   law.fill_(2*sign)
   with (folder/f'input_{name}{sc}.csv').open('w',buffering=1) as f:
    wr=csv.writer(f);wr.writerow('frame j mN rhs status'.split())
    for k in range(615,1201,20):
     reset(k)
     assert abs(inv.item()*sc-1)<1e-6 and int(law)==sign*2
     for j in range(31):
      if j in (0,1,2,3,5,10,15,30):
       val=float(rms(actual())*1e3)
       assert np.isfinite(val)
       wr.writerow([k,j,val,float(rms(rhs)*1e3),'ok'])
      if j==30:break
      if name=='recovered':
       obs.copy_(actual())
      elif name=='min_late' and j<15:
       obs.copy_(rhs)
      else:
       ref=rhs.clone()
       law.fill_(sign*(2 if name=='same' else 1))
       ev.replay()
       obs.copy_(rhs)
       law.fill_(2*sign)
       ev.replay()
       err=float(rms(ref-rhs))
       assert err<2e-6+1e-6*float(rms(ref)),(err,k,j)
       rhs.copy_(ref)
      graph.replay()
      if not status[0,2].eq(0).item() or diag.any().item() or not result[0].item():
       wr.writerow([k,j+1,'','','failed']);break
   print(sc,name,flush=True)
if __name__=='__main__':
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):run(sys.argv[1])
