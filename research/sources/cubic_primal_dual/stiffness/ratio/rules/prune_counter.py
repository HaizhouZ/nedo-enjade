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
 root=root/'prune'
 stage=os.environ['PART']
 specs=json.load(open(root/f'{tag}_{stage}.json'))
 keys=list(dict.fromkeys(t for spec in specs.values() for t in spec['terms']))
 W=torch.zeros((3,len(keys)),device='cuda')
 C=torch.zeros((13,3),device='cuda')
 def expr(r,p,s,w,c):
  f=inputs(r,p,s,pool)
  v=sum(f[key]*w[:,i] for i,key in enumerate(keys))
  L=logscale(r,p,s,c)
  return v*L.exp(),L
 fx=torch.fx.symbolic_trace(expr)
 fx.graph.eliminate_dead_code();fx.recompile()
 def predict():
  d,L=fx(rhs[None],-state.hist.last_gradient,state.hist.last_update,W,C)
  proposal.copy_(d[0])
  return torch.stack([proposal.abs().amax(),(status[0,2]!=0)|(diag!=0).any()|(~torch.isfinite(rhs)).any()|(~state.result[0].bool())]).float(),L
 predict()
 pred=torch.cuda.CUDAGraph()
 with gpu._suspend_capture_gc(),torch.cuda.graph(pred,stream=torch.cuda.current_stream()):flag,L=predict()
 k=1075
 spec=specs['base']
 ww=torch.tensor(spec['weight'][0],device='cuda')
 minus=ww.clone();minus[:,keys.index('rsmoothH')]=0
 C.copy_(torch.tensor(spec['controller'],device='cuda'))
 for name in ['onlyScale','onlyDirection','teacherNorm','teacherFirst','teacherAfter3']:
  reset(k)
  with open(root/'roll'/f'probe_{name}.csv','w',buffering=1) as f:
   wr=csv.writer(f);wr.writerow('j R dx peak_share vertex x y z Fx Fy Fz Rx Ry Rz dx0 dx1 dx2 full_um omit_um'.split())
   for j in range(200):
    W.copy_(ww);pred.replay()
    base=proposal.clone()
    W.copy_(minus);pred.replay()
    alt=proposal.clone()
    u=rms(base);v=rms(alt)
    target=torch.from_numpy(np.load(root/"cache/fb_1075.npy",mmap_mode="r")[j,1].copy()).cuda()
    if name=="onlyScale" and j==0:proposal.copy_(base*(v/u))
    elif name=="onlyDirection" and j==0:proposal.copy_(alt*(u/v))
    elif name=="teacherNorm" and j==0:proposal.copy_(base*(rms(target)/u))
    elif name=="teacherFirst" and j==0:proposal.copy_(target)
    elif name=="teacherAfter3" and j>=3:proposal.copy_(base*(rms(target)/u))
    elif name=='scale':proposal.copy_(base*(v/u.clamp_min(1e-25)))
    elif name=='direction':proposal.copy_(alt*(u/v.clamp_min(1e-25)))
    elif not (name=='omit' or name=='first' and j==0 or name=='first3' and j<3 or name=='first10' and j<10 or name=='after3' and j>=3 or name=='after10' and j>=10 or name=='after30' and j>=30):proposal.copy_(base)
    if not bool(proposal.abs().max()<.01):break
    pre=rhs.clone()
    play.replay();valid()
    force=actual()
    power=force.square().sum(1);i=power.argmax()
    wr.writerow([j+1,float(rms(force)*1e3),float(rms(proposal)*1e6),float(power[i]/power.sum()),int(i),*trial[i].tolist(),*force[i].tolist(),*pre[i].tolist(),*(proposal[i]*1e6).tolist(),float(u*1e6),float(v*1e6)])
  print(name,j+1,float(rms(force)*1e3),flush=True)
@torch.fx.wrap
def pool(v):
 return mesh.neighbor_mean(v[0])[None]
if __name__=='__main__':
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):run(sys.argv[1])
