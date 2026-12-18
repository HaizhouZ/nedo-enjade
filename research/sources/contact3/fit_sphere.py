from evaluate import *
from sphere import q,v,x,n,zup
from enjade import SimulationCfg
from nedo.train import runner
from types import SimpleNamespace
from yielding import requested
import arena,time,math
from per_sample import backward_unit,sample_step
from nedo.state import History
out=Path('overfit')
bodies=zup(np.load('../long_fb/full.npz')['body'])
def main():
 torch.manual_seed(317)
 cfg=SimulationCfg(dt=1/300,sweeps=1);cfg.solver.inner=8;cfg.solver.linesearch=False;cfg.solver.hybrid_dat_coordinates='auto'
 area=arena.Area()
 with area:probe=Probe(clip,300,p.margin,gap=p.gap,fb_width=p.fb_width,material=ShellMaterial(thickness=th,young=E,density=400.,bending_modulus=D),stiffness=p.stiffness,friction=p.friction,check_assembly=False,hybrid_dat='auto',cold_reseed=False,quadratic=False,solver_cfg=cfg)
 w,o=probe.world,probe.owner
 w.set_kinematics(q,v);w.set_targets(np.concatenate([x,bodies[1]]))
 tar,status,diag,pos,vel=map(torch.from_dlpack,(w.target,o.integration.status,o.assembly.data.diagnostic,w.position_data,w.velocity))
 targets=torch.tensor(bodies,device='cuda')
 net=LearnedOptimizer().cuda().eval()
 initial=torch.load('../official_fb/train/weights_500000.pt',map_location='cpu',weights_only=True)['network']
 net.load_state_dict(initial)
 state=WorldBatch([AcceptedSample('sphere',p,{'frame':0},probe)],net,1);state.precondition=False
 be=state.backend;h=state.hist;trial=be.trials[0]
 params=list(net.parameters())
 for z in params:z.grad=torch.zeros_like(z)
 grads=[z.grad for z in params]
 rate=float(sys.argv[1]);tag=sys.argv[2]
 opts=runner.build_optimizers(net,SimpleNamespace(optimizer='muon',weight_decay=1e-6,lr=rate,lr_schedule=[dict(rate=rate)]))
 opt=runner.GraphedOptimizers(opts,net,torch.device('cuda'),1);opt.set_lr(rate)
 regions=[(arena.chunks[0].address,(16<<30)-area.left)]+area.saved
 buf=[torch.empty(b,device='cuda',dtype=torch.uint8) for a,b in regions]
 C=gpu.cudart
 def image(restore):
  for (addr,b),t in zip(regions,buf):
   dst,src=(addr,t.data_ptr()) if restore else (t.data_ptr(),addr)
   gpu._cuda(C.cudaMemcpyAsync,dst,src,b,C.cudaMemcpyKind.cudaMemcpyDeviceToDevice,torch.cuda.current_stream().cuda_stream)
 image(False)
 def reset():
  image(True);h.last_gradient.zero_();h.last_update.zero_();h.log_scale.fill_(math.log(net.initial_scale))
 valid=torch.ones((),dtype=torch.bool,device='cuda')
 stats=torch.zeros(4,device='cuda')
 def start():
  valid.fill_(True);o.contact.history.previous.copy_(o.contact.history.rows);o.begin_frame();be.evaluate_native(o,first=1)
 def train():
  with torch.no_grad():g=-state.force()
  dx,hn,leaves=sample_step(net,g,h,state.mask,state.graph)
  with torch.no_grad():
   full=torch.zeros_like(trial)[None];full[0,:n].copy_(dx[0]);be.load_proposal(full,valid.view(1));be.advance(state.stage)
   post=state.force()
   ok=state.valid(post)&torch.isfinite(dx).all()&torch.isfinite(hn.log_scale).all()
   h.last_gradient.copy_(g);h.last_update.copy_(dx);h.log_scale.copy_(hn.log_scale)
  r=backward_unit(dx,leaves,-post,ok,params)
  valid.logical_and_(ok[0]&torch.isfinite(r).all())
  stats.copy_(torch.stack([g.square().mean().sqrt(),post.square().mean().sqrt(),r[0],r[2]]))
 @torch.no_grad()
 def infer():
  state.step(False);valid.logical_and_(state.result[0].bool())
 def capture(fn):
  gr=torch.cuda.CUDAGraph()
  with gpu._suspend_capture_gc(),torch.cuda.graph(gr,stream=torch.cuda.current_stream()):fn()
  return gr
 start();infer();infer()
 gs=capture(start);gi=capture(infer);gc=capture(o.commit_frame)
 for _ in range(3):
  train();opt.step(grads,1)
 gt=capture(train)
 # Discard all warmup updates and moments.
 net.load_state_dict(initial)
 for optimizer in opts.values():
  for st in optimizer.state.values():
   for val in st.values():
    if torch.is_tensor(val):val.zero_()
 print('ready',tag,rate,flush=True)
 def checkpoint(name):
  torch.save(dict(network=net.state_dict(),steps=steps,lr=rate,source='official_fb/500000',scene='sphere',target='post FB'),out/(name+'.pt'))
 def run(name,training,end):
  nonlocal steps
  reset();starttime=time.perf_counter()
  traj=torch.empty((end,n,3),device='cuda');speeds=torch.empty(end,device='cuda')
  for k in range(1,end+1):
   if requested():raise SystemExit(75)
   tar[n:].copy_(targets[k]);status[:,2:].zero_();gs.replay()
   for j in range(15):
    if training:gt.replay();opt.step(grads,1);steps+=1
    else:gi.replay()
   traj[k-1].copy_(trial[:n]);gc.replay();speeds[k-1]=vel[:n].norm(dim=1).max()
   if not (valid & (status[0,2]==0)&~diag.any()&(speeds[k-1]<100)).item():
    print('FAIL',name,k,status.tolist(),diag.tolist(),float(speeds[k-1]),flush=True);return False
   if k%30==0 and trial[:n].abs().amax().item()>2:print("OUT_OF_SCENE",name,k,flush=True);return False
   if k%300==0:
    print(name,k,'steps/s',round(k*15/(time.perf_counter()-starttime)),stats.tolist(),flush=True)
   if training and k in (600,900,1200):checkpoint(name+'_'+str(k))
  y=traj[599:].reshape(-1,5,2601,3);z=torch.complex(y[...,0],y[...,1])
  phi=np.rad2deg(np.unwrap((z*z[:1].conj()).sum(-1).angle().cpu().numpy().astype(float),axis=0))
  print('ANGLES',name,phi[600].round(2),phi.mean(1)[[300,600,-1]],'peak_speed',speeds.max().item(),flush=True)
  np.savetxt(out/(name+'.csv'),np.c_[np.arange(600,end+1),phi,phi.mean(1)],delimiter=',',header='frame,inner,L2,L3,L4,outer,mean',comments='')
  if not training:np.savez('rollout/'+name+'.npz',trial=traj.cpu().numpy(),stats=speeds.cpu().numpy())
  return True
 steps=0
 if os.getenv('BASELINE'):assert run(tag+'_base',False,1800)
 for ep in range(1,int(sys.argv[3])+1):
  name=tag+'_'+str(ep)
  ok=run(name,True,1200)
  if not ok:break
  if not run(name+'_eval',False,1800):break
if __name__=='__main__':
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):main()
