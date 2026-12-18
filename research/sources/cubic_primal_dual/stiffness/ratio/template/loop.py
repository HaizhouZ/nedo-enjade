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
 root=root/'template'
 np.save(root/'edges.npy',state.edges.cpu().numpy())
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
 models=json.loads((root/'weights.json').read_text())[tag]
 def predict(name,spec,k,j):
  r=rhs;s=state.hist.last_update[0];pr=-state.hist.last_gradient[0]
  mag=lambda x:x.square().mean().clamp_min(1e-35).sqrt()
  g=mag(r)
  f={'s':s,'pr':pr,'r':r}
  if 'j' in spec['cols']:f['j']=r/jac()
  if 'local' in name.lower() or name in ('adaptiveGraph','mix'):
   f['local']=r*g/(r.norm(dim=-1,keepdim=True)+g)
  if 'initial' in spec['cols']:f['initial']=r/g if j==0 else torch.zeros_like(r)
  if 'clip' in name.lower():
   f['cl1']=g*torch.tanh(r/g);f['pcl1']=g*torch.tanh(pr/g);f['cs1']=mag(s)*torch.tanh(s/mag(s))
  def get(key):
   if key.startswith('a'):return get(key[1:])*(mag(s)/g if j else 0.)
   if key.startswith('N'):return state.graph.neighbor_mean(get(key[1:]))
   return f[key]
  return sum(coef*get(key) for coef,key in zip(k,spec['cols']))
 for desc in os.getenv('LIST','GD:fixed,HB:fixed,Jacobi:fixed,JacobiHB:fixed,graphJac:fixed,gLocalHB:fixed,adaptiveGraph:fixed,adaptiveGraph:all,adaptiveGraph:step,adaptiveClip:fixed').split(','):
  name,mode=desc.split(':')
  spec=models[name]
  nstep=int(os.getenv('HORIZON','15'))
  with (root/f'{tag}_{name}_{mode}_{nstep}.csv').open('w',buffering=1) as outcsv:
   wr=csv.writer(outcsv);wr.writerow('frame j residual_mN dx_um status'.split())
   complete=[]
   for k in range(615,1201,20):
    reset(k)
    for j in range(nstep):
     theta=spec[mode][j] if mode=='step' else spec[mode]
     proposal.copy_(predict(name,spec,theta,j))
     maximum=proposal.abs().max().item()
     if not np.isfinite(maximum) or maximum>.01:
      wr.writerow([k,j+1,'',float(rms(proposal)*1e6),'guard']);break
     play.replay()
     if int(status[0,2]) or int(diag.any()) or not int(state.result[0]) or not rhs.isfinite().all().item():
      wr.writerow([k,j+1,'',float(rms(proposal)*1e6),'invalid']);break
     if j+1 in (1,2,3,5,10,15,30,50,100,150,nstep):
      val=float(rms(actual())*1e3)
      wr.writerow([k,j+1,val,float(rms(proposal)*1e6),'ok'])
      if j+1==nstep:complete.append(val)
   print(tag,desc,len(complete),np.median(complete) if complete else None,flush=True)
if __name__=='__main__':
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):run(sys.argv[1])
