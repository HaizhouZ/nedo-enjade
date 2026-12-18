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
 with area:probe=Probe(clip,300,p.margin,gap=p.gap,fb_width=p.fb_width,material=ShellMaterial(thickness=th,young=E,density=400.,bending_modulus=D),stiffness=p.stiffness,friction=p.friction,check_assembly=pcg,hybrid_dat='auto',cold_reseed=True,quadratic=True,solver_cfg=cfg)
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
  pick=(hi>=n)&(hi<n+2562)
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
 # Same initial displacement field for all laws. The free trajectory uses the original FB500 as well.
 moved=torch.zeros_like(trial)
 paths=np.zeros((60,n,3),np.float32) if tag=='fb' else np.load(dest/'fb_displacement.npy')
 ks=[]; samples=[]; trace=[]; scale=[]
 def describe(frame,j,z):
  for t in (0,1):
   a=z[(z[:,0]==t)&(z[:,1]>1e-6)&(z[:,3]>0)&(z[:,4]>.01)]
   if not len(a):continue
   k=a[:,6];dep=a[:,1];q=a[:,3];u=dep+q*a[:,2]
   k3=(1-(1+4*q*5e5*u).rsqrt())/q*a[:,4]
   ks.append([frame,j,t,len(a),k.median().item(),k.quantile(.9).item(),k3.median().item(),k3.quantile(.9).item(),dep.median().item(),a[:,5].sum().item(),a[:,7].max().item()])
   if j==0 and tag=='fb':
    samples.append(np.column_stack([np.full(len(a),frame),a.cpu().numpy()]))
 def rms(t):return float(t.double().norm()/n**.5)
 def cforce():
  free.force_only()
  return (rhs.double()+free.r[:n].double()).clone()
 def snapshot(j):
  if not state.result[0].item() or status[0,2].item() or diag.any().item() or not rhs.isfinite().all():return False
  now=trial[:n].clone()
  cc=cforce()
  steps.append([k,j,rms(rhs),rms(now-pos),rms(rhs-prev),rms(cc-contact),float(torch.nn.functional.cosine_similarity(rhs.flatten().double(),prev.flatten(),dim=0)),rms(cc),float((now-pos).abs().max())])
  return True
 reset(605);step();step()
 graph=torch.cuda.CUDAGraph()
 with gpu._suspend_capture_gc(),torch.cuda.graph(graph,stream=torch.cuda.current_stream()):step()
 for i,k in enumerate(range(605,1201,10)):
  reset(k)
  np.testing.assert_allclose(trial[:n].cpu().numpy(),old['initial'][i],rtol=0,atol=2e-7)
  describe(k,0,packet())
  start=trial[:n].clone();g0=rhs.double().clone();c0=cforce()
  steps=[[k,0,rms(g0),0,0,0,1,rms(c0),0]]
  for j in range(1,16):
   pos=trial[:n].clone();prev=rhs.double().clone();contact=cforce()
   graph.replay()
   if not snapshot(j):break
   if j in (1,5,15):describe(k,j,packet())
   if j==1 and tag=='fb':paths[i]=(trial[:n]-start).cpu().numpy()
  trace.extend(steps)
  if i%10==0:print(k,steps[-1][:3],flush=True)
  reset(k)
  be=state.backend
  moved[:n].copy_(torch.from_numpy(paths[i]))
  enabled=torch.ones(1,device='cuda',dtype=torch.bool)
  # Hold incoming state and geometry fixed up to the intervention, let the native code do recovery and re-evaluation.
  pos=trial[:n].clone();prev=rhs.double().clone();contact=cforce()
  be.load_proposal(moved[None],enabled)
  be.advance(state.stage)
  assert not status[0,2].item() and not diag.any().item()
  delta=trial[:n]-pos
  new=rhs.double()
  cc=cforce()
  scale.append([k,rms(delta),float((delta-moved[:n]).abs().max()),rms(prev),rms(new),rms(new-prev),rms(cc-contact),float(torch.nn.functional.cosine_similarity(new.flatten(),prev.flatten(),dim=0)),rms((cc-contact)-(new-prev))])
 if tag=='fb':
  np.save(dest/'fb_displacement.npy',paths);np.save(dest/'initial.npy',np.concatenate(samples))
 for suff,cols,rows in [('contact','frame j sphere count k50 k90 k3med k3p90 depth force damp',ks),('trace','frame j rms dx dg dc cos c max_dx',trace),('same','frame dx err r0 r1 dg dc cos dbulk',scale)]:
  with open(dest/f'{tag}_{suff}.csv','w') as f:
   wr=csv.writer(f);wr.writerow(cols.split());wr.writerows(rows)
if __name__=='__main__':
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):run(sys.argv[1])
