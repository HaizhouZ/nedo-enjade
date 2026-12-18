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
 root=root/'rules'
 def jac():
  o.assembly.call_bulk()
  diagv=view(o.assembly.data.bulk_diagonal).reshape(-1,3)[:n].clone()
  rows=view(h.rows)[0,:int(status[0,1])].long();rows=rows[rows>=0]
  pkt=view(o.assembly.contact_inputs)[0,rows]
  ids=pkt[:,:4].contiguous().view(torch.int32).long();wt=pkt[:,4:8]
  ok=(ids>=0)&(ids<n)&(wt!=0)
  H=pkt[:,[11,14,16]]
  diagv.index_add_(0,ids[ok],(wt.square()[:,:,None]*H[:,None,:])[ok])
  return diagv
 proposal=torch.zeros_like(rhs)
 class Policy:
  initial_scale=net.initial_scale
  def __call__(self,gradient,history,**kw):
   d=proposal[None]
   return d,fb.History(gradient,d,history.log_scale)
 state.net=Policy()
 reset(605);step();step()
 play=torch.cuda.CUDAGraph()
 with gpu._suspend_capture_gc(),torch.cuda.graph(play,stream=torch.cuda.current_stream()):step()
 from library import inputs,rms as amplitude
 global mesh
 mesh=state.graph
 from clock import logscale
 root=root/'prune/gain'
 stage=os.environ['PART']
 specs=json.load(open(root/f'{tag}_{stage}.json'))
 keys=list(dict.fromkeys(t for spec in specs.values() for t in spec['terms']))
 W=torch.zeros((3,len(keys)),device='cuda')
 C=torch.zeros((13,3),device='cuda')
 G=torch.zeros(2,device="cuda")
 def expr(r,p,s,w,c,par):
  f=inputs(r,p,s,pool)
  v=sum(f[key]*w[:,i] for i,key in enumerate(keys))
  L=logscale(r,p,s,c)+par[1]*(amplitude(r).log()-par[0]).clamp_min(0)* (amplitude(s)>=1e-14)
  return v*L.exp(),L
 fx=torch.fx.symbolic_trace(expr)
 fx.graph.eliminate_dead_code();fx.recompile()
 def predict():
  d,L=fx(rhs[None],-state.hist.last_gradient,state.hist.last_update,W,C,G)
  proposal.copy_(d[0])
  return torch.stack([proposal.abs().amax(),(status[0,2]!=0)|(diag!=0).any()|(~torch.isfinite(rhs)).any()|(~state.result[0].bool())]).float(),L
 predict()
 pred=torch.cuda.CUDAGraph()
 with gpu._suspend_capture_gc(),torch.cuda.graph(pred,stream=torch.cuda.current_stream()):flag,L=predict()
 frames=list(map(int,os.environ['FRAMES'].split(','))) if os.getenv('FRAMES') else list(range(615,1201,20) if stage=='test' else range(645,1201,60))
 if os.getenv('ONLY'):specs={key:specs[key] for key in os.environ['ONLY'].split(',')}
 steps=int(os.getenv('HORIZON','200'))
 for label,spec in specs.items():
  W.zero_();W[:,[keys.index(t) for t in spec['terms']]]=torch.tensor(spec['weight'][0],device='cuda')
  C.copy_(torch.tensor(spec['controller'],device='cuda'))
  pivot,delta=spec.get('gain',[1.,0.])
  G.copy_(torch.tensor([np.log(pivot),delta],device='cuda'))
  path=root/'roll'/f"{os.getenv('PREFIX','')}{stage}_{tag}_{label}.csv"
  with open(path,'w',buffering=1) as f:
   wr=csv.writer(f);wr.writerow('frame j R dx status rhs maxdx aX aY aZ corr_rs peak_share'.split())
   complete=[]
   for k in frames:
    reset(k)
    for j in range(steps):
     pred.replay()
     mx,bad=flag.tolist()
     if not np.isfinite(mx) or mx>.01 or (bad and j>0):
      wr.writerow([k,j+1,'',mx,'guard' if not bad else 'invalid']);break
     record=(j+1 in (1,3,5,10,15,30,50,100,150,steps) or os.getenv('TRACE'))
     if record:
      rs=state.hist.last_update[0]
      pre=torch.stack([rms(rhs)*1e3,(rs*rhs).sum()/((rs.norm()*rhs.norm()).clamp_min(1e-28))])
     play.replay()
     if record:
      if int(status[0,2]) or int(diag.any()) or not int(state.result[0]) or not rhs.isfinite().all().item():
       wr.writerow([k,j+1,'',mx,'invalid']);break
      force=actual()
      val=float(rms(force)*1e3)
      power=force.square().sum(1)
      wr.writerow([k,j+1,val,float(rms(proposal)*1e6),'ok',float(pre[0]),mx*1e6,*(L[0].exp()*1e6).tolist(),float(pre[1]),float(power.max()/power.sum())])
      if j==steps-1:complete.append(val)
  print(stage,tag,label,len(complete),np.median(complete) if complete else None,flush=True)
@torch.fx.wrap
def pool(v):
 return mesh.neighbor_mean(v[0])[None]
if __name__=='__main__':
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):run(sys.argv[1])
