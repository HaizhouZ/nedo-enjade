from evaluate import *
from sphere import z,q,v,x,n,zup,body
from enjade import SimulationCfg
from enjade.common.fields import Field
from bulk import Free
import arena
bodies=zup(np.load('../long_fb/full.npz')['body'])
saved=np.load('rollout/PCG5x8_settled.npz')['q']
view=torch.from_dlpack
@torch.no_grad()
def run(kind):
 pcg=kind.startswith('pcg')
 cfg=SimulationCfg(dt=1/300,sweeps=1)
 cfg.solver.inner=100 if kind=='pcg100' else 8;cfg.solver.linesearch=True;cfg.solver.hybrid_dat_coordinates='auto'
 area=arena.Area()
 with area:probe=Probe(clip,300,p.margin,gap=p.gap,fb_width=p.fb_width,material=ShellMaterial(thickness=th,young=E,density=400.,bending_modulus=D),stiffness=p.stiffness,friction=p.friction,check_assembly=pcg,hybrid_dat='auto',cold_reseed=True,quadratic=True,solver_cfg=cfg)
 w,o=probe.world,probe.owner
 seed=np.load('rollout/settled.npz')
 w.set_kinematics(seed['q'],seed['v']);w.set_targets(np.concatenate([x,bodies[601]]))
 h=o.contact.history
 status=view(o.integration.status);diag=view(o.assembly.data.diagnostic)
 trial=view(o.integration.trial).view(-1,3)
 I=view(o.integration.integers)[0];S=view(o.integration.scalars)[0]
 mass=S[int(I[Field.particle_mass]):][:n,None]
 inertia=S[int(I[Field.inertia]):][:3*n].view(n,3)
 from native_ls import NativeSearch
 if kind=='linear':
  import linear_input
  linear_input.activate()
 net=LearnedOptimizer().cuda().eval()
 folder='linear500k' if kind=='linear' else 'train'
 net.load_state_dict(torch.load(folder+'/weights_500000.pt',map_location='cpu',weights_only=True)['network'])
 recovery=o.contact_recovery.calls
 assert len(recovery)==1
 state=fb.WorldBatch([AcceptedSample('sphere',p,{'frame':0},probe)],net,1)
 state.search=NativeSearch(o,probe)
 op=state.local.contacts[o]
 assert op.p==0
 import csv
 multiplier=torch.ones((),device='cuda')
 base=state.search
 state.search=lambda proposed:base(proposed)*multiplier
 def reset(k):
  X=np.concatenate([saved[k-2],bodies[k-1]])
  Y=np.concatenate([saved[k-3],bodies[k-2]])
  clip.state=X,(X-Y)*300,np.concatenate([x,bodies[k]])
  probe.prepare(k)
  state.prepare([0],[0])
 def step():
  state.step(False)
  return op.rhs[:n].double().norm()/n**.5
 reset(605)
 step()
 step()
 graph=torch.cuda.CUDAGraph()
 with gpu._suspend_capture_gc(),torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
  rms=step()
 folder=Path('segmented')
 with (folder/f'probe_{kind}.csv').open('w',buffering=1) as file:
  writer=csv.writer(file)
  writer.writerow('frame outer factor before after alpha max_start_delta direction_dot direction_cos merit_dot'.split())
  for k in range(805,996,10):
   pause_if_requested(torch.cuda.synchronize)
   for j in range(10,16):
    path=folder/'dyn_grad'/f'{kind}_{k}_{j}.npz'
    dyn=torch.load(path.with_suffix('.pt'),map_location='cuda',weights_only=True).double()
    with np.load(path) as d:
     ref=torch.as_tensor(d['trial'][:n],device='cuda')
     merit=torch.as_tensor(d['grad'],device='cuda').double()
    for factor in (1.,0.,.25,.5,.05,-.05):
     reset(k)
     multiplier.fill_(1.)
     for _ in range(j):graph.replay()
     before=rms.clone()
     diff=(trial[:n]-ref).abs().max()
     multiplier.fill_(factor)
     graph.replay()
     direction=base.direction[:n].double()
     dot=(dyn*direction).sum()
     vals=torch.stack([before,rms,base.stats[0,0],diff,dot,dot/(dyn.norm()*direction.norm()).clamp_min(1e-30),(merit*direction).sum()])
     assert not status[0,2].item() and not diag.any().item() and state.result[0].item()
     writer.writerow([k,j,factor,*vals.tolist()])
   print(kind,k,flush=True)
if __name__=='__main__':
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):
  for model in ('clip','linear'):
   run(model)
