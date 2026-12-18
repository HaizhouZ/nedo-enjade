import sys, json
from pathlib import Path
import numpy as np, torch
import fb
from fb import gpu, pause_if_requested
from sphere import clip,p,th,E,D
from enjade import ShellMaterial
from training.scan_clothtransformer_collision import Probe
from training.clothtransformer_online import AcceptedSample
from learned_rms import LearnedOptimizer
from sphere import z,q,v,x,n,zup,body
from enjade import SimulationCfg
import time
import os,csv
from enjade.common.fields import Field
out=Path(__file__).resolve().parent
mode,arm=sys.argv[1:3]
arms={'base':(1.,1.)}
for c in [0,50,80,95,105,120,150]:
 arms[f'G{c}']=(c/100,1.)
 arms[f'L{c}']=(1.,c/100)
for c in [80,95,105,120]:
 arms[f'swap{c}']=(c/100,2-c/100)
for c in [80,120]:arms[f'both{c}']=(c/100,c/100)
arms['repeat']=(1.,1.)
assert arm in arms and mode in ['paired','long']
dest=out/('matched' if mode=='paired' else 'long_'+sys.argv[3])
dest.mkdir(exist_ok=False)
(dest/'config.json').write_text(json.dumps(dict(arm=arm,arms=arms),indent=2))
sys.argv=[sys.argv[0],'500000','15','8','1095' if mode=='paired' else '1800']
zz=np.load('full.npz')
for key in ['x','b','f']:assert np.array_equal(z[key],zz[key])
bodies=zup(zz['body'])
np.testing.assert_allclose(body,bodies[:len(body)],atol=1e-7)
@torch.no_grad()
def main():
 tag=sys.argv[1];outer,inner,count=map(int,sys.argv[2:5])
 trace_load=False
 fbmode=True
 settled=True
 first=601
 cfg=SimulationCfg(dt=1/300,sweeps=1 if fbmode else outer)
 cfg.solver.inner=inner;cfg.solver.linesearch=False;cfg.solver.hybrid_dat_coordinates='auto'
 import arena
 area=arena.Area()
 requested={}
 def record_alloc(frame,event,value):
  if event=='return' and frame.f_code.co_name=='__init__' and frame.f_code.co_filename==arena.__file__:
   obj=frame.f_locals.get('self')
   if hasattr(obj,'address'):requested[obj.address]=max(requested.get(obj.address,0),obj.nbytes)
 sys.setprofile(record_alloc)
 with area:probe=Probe(clip,300,p.margin,gap=p.gap,fb_width=p.fb_width,material=ShellMaterial(thickness=th,young=E,density=400.,bending_modulus=D),stiffness=p.stiffness,friction=p.friction,check_assembly=False,hybrid_dat='auto',cold_reseed=False,quadratic=True,solver_cfg=cfg)
 sys.setprofile(None)
 sim,w,o=probe.sim,probe.world,probe.owner
 if settled:
  seed=np.load('settled.npz')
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
  weights=out.parent/'seed317/run/weights_500000.pt'
  net.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True)['network'])
  gains=torch.tensor([[g]*6+[l]*6+[1.]*3 for g,l in arms.values()],device='cuda')
  mult=gains[list(arms).index(arm)].clone()
  def apply_gain(module,args):
   assert args[0].shape[-1]==15
   return (args[0]*mult,)
  net.input_encoder[0].register_forward_pre_hook(apply_gain)
  s=AcceptedSample('sphere',p,{'frame':0},probe)
  state=fb.WorldBatch([s],net,1)
  assert o.linesearch is None and not hasattr(state,'search')
  print('Scale head only. No native search.',flush=True)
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
   o.refresh_outer(1)
   state.prepare_owner(o,False)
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
  traj[599].copy_(torch.from_numpy(seed['q'][:n]))
  residuals=torch.empty((count-first+1,2),device='cuda')
  speed[:600].zero_()
  times=[float('nan')]*600;sweeps=[5]*600
 op=state.local.contacts[o]
 assert not op.p
 h=state.hist
 inv=op.i[0,Field.fb_inverse].view(torch.float32)
 assert abs(inv.item()-.01)<1e-7
 chunks=[(arena.chunks[0].address,(16<<30)-area.left)]+[(v.address,requested[v.address]) for v in arena.scratch.values()]
 total=sum(sz for _,sz in chunks)
 print('snapshot GiB',total/2**30,flush=True)
 assert total<5*2**30
 buffers=[torch.empty(sz,dtype=torch.uint8,device='cuda') for _,sz in chunks]
 fields=[h.last_gradient,h.last_update,h.log_scale,
         op.g,op.rhs,op.B,op.old,op.keys,op.pb,op.po,op.live,op.metric,op.eq_seed,op.free.r,
         state.backend.outputs[o],*state.backend.enabled, meter.i,meter.c,valid,state.predictors[o].previous]
 stash=[torch.empty_like(a) for a in fields]
 def transfer(restore):
  for (raw,size),buf in zip(chunks,buffers):
   dst,src=(raw,buf.data_ptr()) if restore else (buf.data_ptr(),raw)
   gpu._cuda(arena.c.cudaMemcpyAsync,dst,src,size,arena.c.cudaMemcpyKind.cudaMemcpyDeviceToDevice,torch.cuda.current_stream().cuda_stream)
  for a,b in zip(fields,stash):
   if a.numel(): (a if restore else b).copy_(b if restore else a)

 fp=(dest/'trial.csv').open('w')
 writer=csv.writer(fp)
 writer.writerow(('frame','arm','j','force_N','net_N','valid','displacement_m','scale','first_delta','first_ctrl_delta'))
 def branch(k):
  transfer(False)
  x0=op.x[:n].clone();H=op.inputs[3].clone();keys=op.inputs[2].clone()
  for ix,name in enumerate(arms):
   transfer(True)
   assert torch.equal(op.x[:n],x0) and torch.equal(H,op.inputs[3]) and torch.equal(keys,op.inputs[2])
   assert all(torch.equal(a,b) for a,b in zip(fields[:3],stash[:3]))
   mult.copy_(gains[ix])
   vals=[]
   for j in range(1,16):
    g2.replay()
    if j==1:
     if ix==0:dx0=h.last_update.clone();ctrl0=h.log_scale.clone()
     drift=(h.last_update-dx0).norm()/dx0.norm().clamp_min(1e-16)
     logdiff=(h.log_scale-ctrl0).norm()
    r=op.rhs[:n]
    vals.append(torch.stack([r.square().sum(1).mean().sqrt(),r.sum(0).norm(),valid.float(),
                       h.last_update.square().sum(-1).mean().sqrt(),h.log_scale.exp().mean(),drift,logdiff]))
   for j,row in enumerate(torch.stack(vals).cpu().tolist(),1):writer.writerow([k,name,j,*row])
  fp.flush()
  transfer(True)
  mult.copy_(gains[0])
  print('matched',k,flush=True)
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
    g1=capture(start);g2=capture(step);g3=capture(lambda:state.commit_owner(o))
    if final:
     meter.final=True;g4=capture(step);meter.final=False
   else:g1.replay()
   if mode=="paired" and k%10==5:branch(k)
   for j in range(3 if k==first else 1,rounds+1-int(final)):
    inspect_step=trace_load and k in observer.frames and j in (1,2,5,10,15)
    if inspect_step:before=observer.before()
    g2.replay()
    if inspect_step:observer.after(k,j,before)
   if final:g4.replay()
   r=state.local.contacts[o].rhs[:n]
   residuals[k-first]=torch.stack([r.square().sum(1).mean().sqrt(),r.sum(0).norm()])
   g3.replay()
  else:sim.graph.replay()
  torch.cuda.current_stream().synchronize()
  times.append((time.perf_counter()-t)*1000)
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
 print('END',tag,k,np.mean(times[first:] or times))
 if mode=="paired" and not error:fp.close();return
 if trace_load:return
 if error:
  error.update(log_scale=state.hist.log_scale.flatten().tolist(),trial_force_rms_N=float(residuals[k-first,0]))
  xyz=trials[k-1].view(5,2601,3)
  error.update(min_xyz=xyz.amin(1).tolist(),max_xyz=xyz.amax(1).tolist(),com=xyz.mean(1).tolist(),count_out=(xyz.abs().amax(2)>2).sum(1).tolist(),speeds=speed[k-1].tolist())
  np.savez_compressed(dest/'partial.npz',frames=np.arange(first,k+1),metrics=meter.data[first-1:k,-1,0].double().cpu().numpy(),residual_N=residuals[:k-first+1].cpu().numpy(),bounds=torch.stack((trials[first-1:k].view(-1,5,2601,3).amin(2),trials[first-1:k].view(-1,5,2601,3).amax(2)),dim=2).cpu().numpy(),sampled=trials[first-1:k:30].cpu().numpy(),last=xyz.cpu().numpy(),speed=speed[first-1:k].cpu().numpy())
  Path(dest,tag+'_scale_only_failure.json').write_text(json.dumps(error,indent=2))
  raise RuntimeError(error)
 assert meter.i.item()==count*outer
 start_xy=seed['q'][:n].reshape(5,2601,3)[...,:2].astype(np.float64)
 initial=start_xy[...,0]+1j*start_xy[...,1]
 xy=trials[first-1:k].cpu().numpy().reshape(-1,5,2601,3)[...,:2]
 zz=xy[...,0].astype(np.float64)+1j*xy[...,1]
 phases=np.angle((zz*initial.conj()).sum(-1))
 angles=np.rad2deg(np.unwrap(np.vstack((np.zeros((1,5)),phases)),axis=0))[1:]
 metrics=meter.data[first-1:k,-1,0].double().cpu().numpy()
 residual=residuals.cpu().numpy()
 assert np.isfinite(angles).all() and np.isfinite(metrics).all() and np.isfinite(residual).all()
 np.savez_compressed(dest/'curve.npz',frames=np.arange(first,k+1),angle_deg=angles,metrics=metrics,residual_N=residual,ms=times[first-1:])
 records=[]
 for lo,hi in [(601,1200),(1201,1800)]:
  sl=slice(lo-first,hi-first+1); a=metrics[sl]
  load=a[:,1].sum()
  records.append(dict(first=lo,last=hi,angle_deg=angles[hi-first].mean(),
   p95_force_rms_N=np.percentile(residual[sl,0],95),p95_net_force_N=np.percentile(residual[sl,1],95),
   layer_deg=angles[hi-first].tolist(),load_N=load/len(a),slip_m_s=a[:,5].sum()/load,
   force_rms_N=np.median(residual[sl,0]),net_force_N=np.median(residual[sl,1]),
   mean_ms=np.mean(times[lo-1:hi]),signed_gap_pct=100*(.6*a[:,5].sum()+a[:,9].sum())/(.6*a[:,5].sum())))
 Path(dest,tag+'_scale_only.json').write_text(json.dumps(records,indent=2,allow_nan=False,default=float))
if __name__=='__main__':
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):main()
