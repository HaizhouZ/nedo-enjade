from evaluate import *
from sphere import z,q,v,x,n,zup,body
from enjade import SimulationCfg
import time
out=Path("../stationary")
zz=np.load('../long_fb/full.npz')
for key in ['x','b','f']:assert np.array_equal(z[key],zz[key])
bodies=zup(zz['body'])
np.testing.assert_allclose(body,bodies[:len(body)],atol=1e-7)
@torch.no_grad()
def main():
 tag=sys.argv[1];outer,inner,count=map(int,sys.argv[2:5])
 fbmode=tag.startswith('fb')
 cfg=SimulationCfg(dt=1/300,sweeps=1 if fbmode else outer)
 cfg.solver.inner=8;cfg.solver.linesearch=True;cfg.solver.hybrid_dat_coordinates='auto'
 probe=Probe(clip,300,p.margin,gap=p.gap,fb_width=p.fb_width,material=ShellMaterial(thickness=th,young=E,density=400.,bending_modulus=D),stiffness=p.stiffness,friction=p.friction,check_assembly=False,hybrid_dat='auto',cold_reseed=False,quadratic=True,solver_cfg=cfg)
 sim,w,o=probe.sim,probe.world,probe.owner

 import csv
 sys.path.insert(0,str(Path('../merit_unit').resolve()))
 from chain import Contact
 from training.enjade_dual_training import NativeDualTraining
 be=NativeDualTraining([o],quadratic=True)
 op=Contact(o)
 w.set_kinematics(q,v);w.set_targets(np.concatenate([x,bodies[1]]))
 pos,tar,status,diag=[torch.from_dlpack(y) for y in (w.position_data,w.target,o.integration.status,o.assembly.data.diagnostic)]
 targets=torch.tensor(bodies,device='cuda')
 trial=be.trials[0]
 rhs=be.baseline_rhs[0][:n]
 buf=torch.zeros_like(trial)
 zero=torch.zeros_like(trial)
 step=torch.zeros_like(trial)
 def ls():
  line()
  step.copy_(be.soft_steps[0])
 line=o.linesearch
 assert line is not None
 o.linesearch=ls
 def rms(x):return x[:n].double().square().mean().sqrt()
 def inspect_round():
  op.snapshot()
  pre=rms(rhs)
  o.solve_outer()
  o.prepare_outer(0)
  be.force[o]()
  force=be.outputs[o][:n]
  buf.zero_();op.score(step,buf)
  g=buf[:n]-force
  via=op.metric[3].sqrt()
  actual=trial-op.prev
  a=[pre,rms(step),rms(actual),rms(rhs),rms(force),rms(g),rms(buf),via,rms(force-rhs),rms(pos.view(-1,3)-trial),rms(actual-step),rms(be.anchors[0]-trial),op.metric[4].clone(),diag.abs().max(),status[0,2].clone()]
  assert op.p==0
  op.old[1].fill_(-1)
  buf.zero_();op.score(step,buf)
  detached=buf[:n]-force
  via_rms=rms(g-detached)
  detached_rms=rms(detached)
  op.snapshot()
  buf.zero_();op.score(zero,buf)
  a.extend([rms(buf[:n]-force),rms(buf),detached_rms,via_rms])
  return torch.stack(a)
 def normal():
  o.contact.history.previous.copy_(o.contact.history.rows)
  o.advance(outer)
 log=open(out/(tag+'.csv'),'w',buffering=1)
 wr=csv.writer(log);wr.writerow('frame iter pre dx actual rhs force merit extra via_norm rhs_err trial_err dx_err anchor_gap contacts diag status zero zero_extra detached via_rms'.split())
 sim.enable_graph()
 for k in range(1,count+1):
  pause_if_requested(torch.cuda.synchronize)
  tar[n:].copy_(targets[k]);status[:,2:].zero_()
  if k in (650,700,750,800,850,900,950,1000,1050,1100,1150,1200):
   o.contact.history.previous.copy_(o.contact.history.rows)
   o.pcg.inner=inner
   o.begin_frame();o.prepare_outer(1)
   arr=[]
   for j in range(120):
    arr.append(inspect_round())
   vals=torch.stack(arr).cpu().numpy()
   for j,row in enumerate(vals):wr.writerow([k,j+1,*row])
   print(k,vals[[0,9,29,59,119]][:,[1,3,5,6,15,16]],flush=True)
   assert np.isfinite(vals).all() and not vals[:,13:15].any() and vals[:,9].max()==0
   if o.final_accept is not None:o.solve_outer(o.final_accept)
   o.commit_frame()
   o.pcg.inner=8
  else:sim.graph.replay()
  torch.cuda.current_stream().synchronize()
  assert not status[0,2].item() and not diag.any().item(),(k,status,diag)
  if k%100==0:print('frame',k,flush=True)
if __name__=='__main__':
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):main()
