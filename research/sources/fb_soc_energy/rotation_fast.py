from evaluate import *
from ls_fast import NativeSearch
from sphere import z,q,v,x,n,zup,body
from enjade import SimulationCfg
import time
out=Path('rollout')
zz=np.load('../long_fb/full.npz')
for key in ['x','b','f']:assert np.array_equal(z[key],zz[key])
bodies=zup(zz['body'])
np.testing.assert_allclose(body,bodies[:len(body)],atol=1e-7)
@torch.no_grad()
def main():
 tag=sys.argv[1];outer,inner,count=map(int,sys.argv[2:5])
 trace_load=sys.argv[5:]==['--trace-load']
 if trace_load:
  from pd_live_load import LiveTrace,ResidualOperator
  assert tag=='fbpd500_settled'
  fb.Operator=ResidualOperator
 fbmode=tag.startswith('fb')
 settled=tag.endswith('_settled')
 first=601 if settled else 1
 cfg=SimulationCfg(dt=1/300,sweeps=1 if fbmode else outer)
 cfg.solver.inner=inner;cfg.solver.linesearch=True;cfg.solver.hybrid_dat_coordinates='auto'
 import arena
 area=arena.Area()
 with area:probe=Probe(clip,300,p.margin,gap=p.gap,fb_width=p.fb_width,material=ShellMaterial(thickness=th,young=E,density=400.,bending_modulus=D),stiffness=p.stiffness,friction=p.friction,check_assembly=False,hybrid_dat='auto',cold_reseed=False,quadratic=True,solver_cfg=cfg)
 sim,w,o=probe.sim,probe.world,probe.owner
 if settled:
  seed=np.load(out/'settled.npz')
  w.set_kinematics(seed['q'],seed['v'])
 else:w.set_kinematics(q,v)
 w.set_targets(np.concatenate([x,bodies[first]]))
 pos,vel,tar,status,diag=[torch.from_dlpack(y) for y in (w.position_data,w.velocity,w.target,o.integration.status,o.assembly.data.diagnostic)]
 targets=torch.tensor(bodies,device='cuda')
 traj=torch.empty((count,n,3),device='cuda');speed=torch.empty((count,4),device='cuda')
 from slip_diag import Meter
 meter=Meter(o,count,outer)
 trials=torch.empty_like(traj)
 final=tag.startswith('fbfinal')
 if fbmode:
  if tag.startswith('fblinear'):
   import linear_input
   linear_input.activate()
  net=LearnedOptimizer().cuda().eval()
  checkpoint_dir=Path('primal_dual_500k' if tag=='fbpd500_settled' else 'linear500k' if tag.startswith('fblinear') else 'train')
  net.load_state_dict(torch.load(checkpoint_dir/'weights_500000.pt',map_location='cpu',weights_only=True)['network'])
  s=AcceptedSample('sphere',p,{'frame':0},probe)
  state=fb.WorldBatch([s],net,1)
  state.search=NativeSearch(o,probe)
  if trace_load:observer=LiveTrace(state,o)
  old=state.backend.evaluate_native
  def refresh(owner,*,first,refresh=True):
   if refresh:owner.refresh_outer(first)
   old(owner,first=first,refresh=False)
  state.backend.evaluate_native=refresh
  if tag.endswith('_compiled'):
   def compiled_step(net,grad,history,mask,graph):
    return net(gradient=grad,history=history,pinned=mask,graph=graph)
   fb.exact_step=compiled_step
  valid=torch.ones((),device='cuda',dtype=torch.bool)
  def start():
   valid.fill_(True)
   o.contact.history.previous.copy_(o.contact.history.rows)
   o.begin_frame()
   state.backend.evaluate_native(o,first=1)
   state.local.refresh([o])
  def step():
   state.step(False)
   meter.record()
   valid.logical_and_(state.result[0].bool())
  def capture(fn):
   g=torch.cuda.CUDAGraph()
   with gpu._suspend_capture_gc(),torch.cuda.graph(g,stream=torch.cuda.current_stream()):fn()
   return g
 else:sim.enable_graph()
 torch.cuda.synchronize()
 times=[];error=None;sweeps=[]
 if settled:
  meter.i.fill_(600*outer)
  traj[:600].copy_(torch.as_tensor(np.load(out/'PCG5x8.npz')['q'][:600],device='cuda'))
  trials[:600].copy_(torch.as_tensor(np.load(out/'PCG5x8.npz')['trial'][:600],device='cuda'))
  speed[:600].zero_()
  times=[float('nan')]*600;sweeps=[5]*600
 for k in range(first,count+1):
  pause_if_requested(torch.cuda.synchronize)
  rounds=15 if tag=='fb30' and k<=600 else outer
  if rounds!=outer:meter.i.fill_(k*outer-rounds)
  sweeps.append(rounds)
  t=time.perf_counter()
  tar[n:].copy_(targets[k]);status[:,2:].zero_()
  if fbmode:
   if k==first:
    start()
    step();step()
    g1=capture(start);g2=capture(step);g3=capture(o.commit_frame)
    if final:
     meter.final=True;g4=capture(step);meter.final=False
   else:g1.replay()
   for j in range(3 if k==first else 1,rounds+1-int(final)):
    inspect_step=trace_load and k in observer.frames and j in (1,2,5,10,15)
    if inspect_step:before=observer.before()
    g2.replay()
    if inspect_step:observer.after(k,j,before)
   if final:g4.replay()
   g3.replay()
  else:sim.graph.replay()
  torch.cuda.current_stream().synchronize()
  times.append((time.perf_counter()-t)*1000)
  if k<605:
   ev=state.search.ev
   print('reset refresh assembly HD LS tail', [u.elapsed_time(v) for u,v in zip(ev,ev[1:])],flush=True)
  if meter.i.item()!=k*outer:print('MISSING',k,meter.i.item(),status.tolist(),diag.tolist(),state.hist.log_scale.tolist(),state.result.tolist(),flush=True)
  trials[k-1].copy_(meter.trial[:n])
  traj[k-1].copy_(pos[:n])
  if k==600 and tag=="PCG5x8":np.savez(out/"settled.npz",q=pos.cpu().numpy(),v=vel.cpu().numpy())
  speed[k-1]=torch.stack([vel[:n].square().sum(1).mean().sqrt(),vel[:n].norm(dim=1).max(),(pos[n:]-targets[k]).abs().max(),status[0,1].float()])
  checks=[int(y) for y in status[0,:3].tolist()]
  if checks[2] or diag.any().item() or (fbmode and not valid.item()) or not torch.isfinite(speed[k-1]).all().item() or speed[k-1,1].item()>100:
   error=dict(frame=k,status=checks,diag=diag.tolist(),speed=speed[k-1].tolist(),valid=valid.item() if fbmode else True)
   print('FAIL',str(error)[:400]);break
  if k%30==0 and trials[k-1].abs().amax().item()>2:error=dict(frame=k,reason='out of scene');print('OUT_OF_SCENE',k);break
  if k%100==0 or k in (1133,count):
   zz=trials[599:k].view(-1,5,2601,3)[...,:2].double().contiguous();zz[0]=traj[599].view(5,2601,3)[...,:2];Z=torch.view_as_complex(zz);ang=np.rad2deg(np.unwrap(torch.angle((Z*Z[:1].conj()).sum(-1)).cpu().numpy(),axis=0));print("spin",k,ang[-1].mean(),flush=True)
  if k in (first,30,120) or k%150==0:print(tag,k,np.mean(times[first:] or times),speed[k-1].tolist(),pos[:n,2].min().item())
 state.search.report()
 print('END',tag,k,np.mean(times[first:] or times))
 if trace_load:return
 result_dir=Path('primal_dual_500k' if tag=='fbpd500_settled' else 'linear500k')
 np.savez(result_dir/(tag+'.npz'),mass=meter.mass.cpu().numpy(),trial=trials[:k].cpu().numpy(),metrics=meter.data[:k].cpu().numpy(),q=traj[:k].cpu().numpy(),stats=speed[:k].cpu().numpy(),ms=times,sweeps=sweeps,outer=outer,inner=inner,error=json.dumps(error))
if __name__=='__main__':
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):main()
