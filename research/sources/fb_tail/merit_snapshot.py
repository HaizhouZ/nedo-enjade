from evaluate import *
from sphere import z,q,v,x,n,zup,body
from enjade import SimulationCfg
import time
out=Path('../merit_full')
zz=np.load('../long_fb/full.npz')
for key in ['x','b','f']:assert np.array_equal(z[key],zz[key])
bodies=zup(zz['body'])
np.testing.assert_allclose(body,bodies[:len(body)],atol=1e-7)
@torch.no_grad()
def main():
 tag=sys.argv[1];outer,inner,count=map(int,sys.argv[2:5])
 fbmode=tag.startswith('fb')
 cfg=SimulationCfg(dt=1/300,sweeps=1 if fbmode else outer)
 cfg.solver.inner=inner;cfg.solver.linesearch=not fbmode and not tag.startswith('no');cfg.solver.hybrid_dat_coordinates='auto'
 probe=Probe(clip,300,p.margin,gap=p.gap,fb_width=p.fb_width,material=ShellMaterial(thickness=th,young=E,density=400.,bending_modulus=D),stiffness=p.stiffness,friction=p.friction,check_assembly=False,hybrid_dat='auto',cold_reseed=False,quadratic=False,solver_cfg=cfg)
 sim,w,o=probe.sim,probe.world,probe.owner
 w.set_kinematics(q,v);w.set_targets(np.concatenate([x,bodies[1]]))
 pos,vel,tar,status,diag=[torch.from_dlpack(y) for y in (w.position_data,w.velocity,w.target,o.integration.status,o.assembly.data.diagnostic)]
 targets=torch.tensor(bodies,device='cuda')
 traj=torch.empty((count,n,3),device='cuda');speed=torch.empty((count,4),device='cuda')
 from slip_diag import Meter
 meter=Meter(o,count,outer)
 trials=torch.empty_like(traj)
 final=tag.startswith('fbfinal')
 if fbmode:
  net=LearnedOptimizer().cuda().eval()
  net.load_state_dict(torch.load('../official_fb/train/weights_500000.pt',map_location='cpu',weights_only=True)['network'])
  net.forward=torch.compile(net.forward,fullgraph=True,dynamic=False,options={'triton.cudagraphs':False})
  s=AcceptedSample('sphere',p,{'frame':0},probe)
  state=fb.WorldBatch([s],net,1)
  valid=torch.ones((),device='cuda',dtype=torch.bool)
  def start():
   valid.fill_(True)
   o.contact.history.previous.copy_(o.contact.history.rows)
   o.begin_frame()
   state.backend.evaluate_native(o,first=1)
  def step():
   state.step(False)
   valid.logical_and_(state.result[0].bool())
  def capture(fn):
   g=torch.cuda.CUDAGraph()
   with gpu._suspend_capture_gc(),torch.cuda.graph(g,stream=torch.cuda.current_stream()):fn()
   return g
 else:sim.enable_graph()
 torch.cuda.synchronize()
 times=[];error=None;sweeps=[]
 for k in range(1,count+1):
  pause_if_requested(torch.cuda.synchronize)
  rounds=15 if tag=='fb30' and k<=600 else outer
  if rounds!=outer:meter.i.fill_(k*outer-rounds)
  sweeps.append(rounds)
  t=time.perf_counter()
  tar[n:].copy_(targets[k]);status[:,2:].zero_()
  if fbmode:
   if k==1:
    start()
    step();step()
    g1=capture(start);g2=capture(step);g3=capture(o.commit_frame)
    if final:
     meter.final=True;g4=capture(step);meter.final=False
   else:g1.replay()
   for r in range(3 if k==1 else 1,rounds+1):
    if k==900 and r in (1,5,15):
     from enjade.common.fields import Field
     view=torch.from_dlpack
     h=o.contact.history;inte=view(o.integration.integers)[0];sc=view(o.integration.scalars)[0]
     def field(f,m=3):
      i=inte[f].item()
      return sc[i:i+m*len(q)].reshape(len(q),m).clone()
     def snap():
      rows=view(h.rows)[0,:status[0,1].item()].long()
      rows=rows[rows>=0]
      return dict(slots=rows,keys=view(h.keys)[0].T[rows],packet=view(o.assembly.contact_inputs)[0,rows],st=view(h.state)[0,rows],data=view(h.data)[0].T[rows],trial=meter.trial.clone(),anchor=state.backend.anchors[0].clone(),rhs=state.force().clone())
     before=snap()
     all_st=view(h.state)[0].clone();all_keys=view(h.keys)[0].T.clone()
     hist=[v.clone() for v in (state.hist.last_gradient,state.hist.last_update,state.hist.log_scale)]
     g2.replay()
     post=snap()
     before["prior_st"]=all_st[post["slots"]];before["prior_keys"]=all_keys[post["slots"]]
     el=view(o.assembly.local.plan.elements)
     tri=o.assembly.local.plan.tri_count
     print(r,el.shape,tri,el[:tri,6].unique(),el[tri:,6].unique(),len(post['slots']),(post['trial']-post['anchor']).abs().max(),view(o.assembly.local.prior0).shape,view(o.assembly.local.prior1).shape)
     torch.save(dict(pre=before,post=post,hist=hist,dx=state.hist.last_update.clone(),old=field(Field.old_q),inertia=field(Field.inertia),mass=field(Field.particle_mass,1),elements=el,tri=tri,p0=view(o.assembly.local.prior0),p1=view(o.assembly.local.prior1),inv=inte.view(torch.float32)[Field.fb_inverse],width=inte.view(torch.float32)[Field.mesh_width],bulk=view(o.assembly.data.bulk_diagonal).reshape(-1,3),c=view(o.contact.compliance)[0,post['slots']],ct=view(o.contact.tangent_compliance)[0,post['slots']],edges=state.edges),out/f'frame900-{r}.pt')
    else:g2.replay()
   if final:g4.replay()
   g3.replay()
  else:sim.graph.replay()
  torch.cuda.current_stream().synchronize()
  times.append((time.perf_counter()-t)*1000)
  assert meter.i.item()==k*outer,(k,meter.i.item())
  trials[k-1].copy_(meter.trial[:n])
  traj[k-1].copy_(pos[:n])
  speed[k-1]=torch.stack([vel[:n].square().sum(1).mean().sqrt(),vel[:n].norm(dim=1).max(),(pos[n:]-targets[k]).abs().max(),status[0,1].float()])
  checks=[int(y) for y in status[0,:3].tolist()]
  if checks[2] or diag.any().item() or (fbmode and not valid.item()) or not torch.isfinite(speed[k-1]).all().item() or speed[k-1,1].item()>100:
   error=dict(frame=k,status=checks,diag=diag.tolist(),speed=speed[k-1].tolist(),valid=valid.item() if fbmode else True)
   print('FAIL',str(error)[:400]);break
  if k in (1,30,120) or k%150==0:print(tag,k,np.mean(times[1:] or times),speed[k-1].tolist(),pos[:n,2].min().item())
 print('END',tag,k,np.mean(times[1:] or times))
 np.savez(out/(tag+'.npz'),mass=meter.mass.cpu().numpy(),trial=trials[:k].cpu().numpy(),metrics=meter.data[:k].cpu().numpy(),q=traj[:k].cpu().numpy(),stats=speed[:k].cpu().numpy(),ms=times,sweeps=sweeps,outer=outer,inner=inner,error=json.dumps(error))
if __name__=='__main__':
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):main()
