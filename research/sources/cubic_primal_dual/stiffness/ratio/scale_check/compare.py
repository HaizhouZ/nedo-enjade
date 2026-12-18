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
 set_level(1.)
 reset(605);step();step()
 graph=torch.cuda.CUDAGraph()
 with gpu._suspend_capture_gc(),torch.cuda.graph(graph,stream=torch.cuda.current_stream()):step()
 net_result=state.result
 assert tag=='fb'
 sys.path.insert(0,str(dest/'ratio/rules'))
 from rule import ExplicitRule
 model=ExplicitRule('fb')
 pnet=state.net
 proposal=torch.zeros_like(rhs)
 class Policy:
  initial_scale=net.initial_scale
  def __call__(self,gradient,history,**kw):
   d=proposal[None]
   return d,fb.History(gradient,d,history.log_scale)
 state.net=Policy()
 def calc():
  proposal.copy_(model.step(rhs,-state.hist.last_gradient[0],state.hist.last_update[0],state.graph.neighbor_mean))
  peak=proposal.abs().amax()
  step()
  return peak
 reset(605);calc();calc()
 play=torch.cuda.CUDAGraph()
 with gpu._suspend_capture_gc(),torch.cuda.graph(play,stream=torch.cuda.current_stream()):peak=calc()
 folder=Path(__file__).resolve().parent
 for sc in [25,400,100]:
  for alg,method in [('net',graph),('rule',play)]:
   result=net_result if alg=='net' else state.result
   set_level(sc/100.)
   with (folder/f'{alg}{sc}.csv').open('w',buffering=1) as outcsv:
    wr=csv.writer(outcsv);wr.writerow('frame j mN status'.split())
    for k in range(615,1201,20):
     reset(k)
     assert abs(inv.item()*sc-1)<1e-6
     for j in range(201):
      if j:
       method.replay()
       if not status[0,2].eq(0).item() or diag.any().item() or not result[0].item() or (alg=='rule' and not peak.item()<=.01):
        wr.writerow([k,j,'','failed']);break
      if j in (0,1,2,3,5,10,15,30,50,100,150,200):
       val=float(rms(actual())*1e3)
       assert np.isfinite(val)
       wr.writerow([k,j,val,'ok'])
   print(sc,alg,flush=True)
if __name__=='__main__':
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):run(sys.argv[1])
