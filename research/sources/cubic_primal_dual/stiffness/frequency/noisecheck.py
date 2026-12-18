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
dest=Path.cwd().parent/'cubic_primal_dual/stiffness/frequency'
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
 # Hold the anchor, contact stencils and incoming multipliers exactly fixed.
 be=state.backend
 reset(605);step();step()
 graph=torch.cuda.CUDAGraph()
 with gpu._suspend_capture_gc(),torch.cuda.graph(graph,stream=torch.cuda.current_stream()):step()
 from enjade.model.data import TransitionPhase
 def evaluate():
  for stage in o.states[TransitionPhase.TRIAL_BIND]:stage()
  be.evaluate_native(o,first=0,refresh=False)
  return rhs.double().clone()
 def rms(t):return float(t.norm()/n**.5)
 result=[]
 for k in range(615,1200,20):
  reset(k)
  for j in range(15):graph.replay()
  assert not status[0,2].item() and not diag.any().item() and state.result[0].item()
  original=trial[:n].clone()
  history=view(h.state).clone()
  ref=rhs.double().clone()
  zero=evaluate()
  shift=rms(zero-ref)
  assert torch.equal(history,view(h.state))
  for i in range(3):
   rng=torch.Generator(device='cuda').manual_seed(k*10+i)
   pert=torch.randn(original.shape,generator=rng,device='cuda')
   pert*=1e-6/rms(pert.double())
   trial[:n].copy_(original+pert)
   pp=trial[:n].double().clone()
   plus=evaluate()
   trial[:n].copy_(original-pert)
   mm=trial[:n].double().clone()
   minus=evaluate()
   trial[:n].copy_(original)
   assert torch.equal(history,view(h.state))
   diff=rms(plus-minus)/2
   length=rms(pp-mm)/2
   result.append([k,i,shift,rms(zero),length,diff,diff/length,rms(plus-zero),rms(minus-zero)])
 with open(dest/f'{tag}_noise.csv','w') as f:
  wr=csv.writer(f);wr.writerow('frame rep shift r15 dx dg ratio up down'.split());wr.writerows(result)
 print(tag,np.median(result,axis=0),flush=True)
if __name__=='__main__':
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):run(sys.argv[1])
