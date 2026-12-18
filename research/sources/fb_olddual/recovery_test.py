from sphere_run import *
import arena,csv
from slip_diag import Meter
@torch.no_grad()
def run(src):
 cfg=SimulationCfg(dt=1/300,sweeps=1)
 cfg.solver.inner=8;cfg.solver.linesearch=True;cfg.solver.hybrid_dat_coordinates='auto'
 area=arena.Area()
 with area:probe=Probe(clip,300,p.margin,gap=p.gap,fb_width=p.fb_width,material=ShellMaterial(thickness=th,young=E,density=400.,bending_modulus=D),stiffness=p.stiffness,friction=p.friction,check_assembly=False,hybrid_dat='auto',cold_reseed=False,quadratic=True,solver_cfg=cfg)
 w,o=probe.world,probe.owner
 seed=np.load(out/'settled.npz')
 w.set_kinematics(seed['q'],seed['v']);w.set_targets(np.concatenate([x,bodies[601]]))
 view=torch.from_dlpack
 tar,status,diag=map(view,(w.target,o.integration.status,o.assembly.data.diagnostic))
 targets=torch.tensor(bodies,device='cuda')
 line=o.linesearch;o.linesearch=None
 net=LearnedOptimizer().cuda().eval()
 weights={a:torch.load(f'train/weights_{a}000.pt',map_location='cuda',weights_only=True)['network'] for a in [160,300]}
 def select(a,b):
  net.load_state_dict({k:weights[b if k.startswith("scale_head.") else a][k] for k in weights[a]})
 select(300,300) if src==500 else select(src,src)
 state=fb.WorldBatch([AcceptedSample('sphere',p,{'frame':0},probe)],net,1)
 be=state.backend;h=o.contact.history
 regions=[(arena.chunks[0].address,(16<<30)-area.left)]+area.saved
 buf=[torch.empty(b,device='cuda',dtype=torch.uint8) for a,b in regions]
 ext=[state.hist.last_gradient,state.hist.last_update,state.hist.log_scale,*state.rhs]
 spare=[torch.empty_like(t) for t in ext]
 def transfer(restore):
  C=gpu.cudart
  for (addr,b),t in zip(regions,buf):
   dst,s=(addr,t.data_ptr()) if restore else (t.data_ptr(),addr)
   gpu._cuda(C.cudaMemcpyAsync,dst,s,b,C.cudaMemcpyKind.cudaMemcpyDeviceToDevice,torch.cuda.current_stream().cuda_stream)
  for a,b in zip(ext,spare):(a if restore else b).copy_(b if restore else a)
 def start():
  h.previous.copy_(h.rows);o.begin_frame();be.evaluate_native(o,first=1)
 def step():state.step(False)
 def capture(fn):
  g=torch.cuda.CUDAGraph()
  with gpu._suspend_capture_gc(),torch.cuda.graph(g,stream=torch.cuda.current_stream()):fn()
  return g
 inds=W=normals=K=initF=None
 from enjade.common.fields import Field
 I=view(o.integration.integers)[0].view(torch.float32)
 inv,width=I[Field.fb_inverse].item(),I[Field.mesh_width].item()
 print('inv width',inv,width,flush=True)
 def contact():
  rows=view(h.rows)[0,:status[0,1].item()].long();rows=rows[rows>=0]
  pkt=view(o.assembly.contact_inputs)[0,rows]
  ix=pkt[:,:4].contiguous().view(torch.int32).long();wt=pkt[:,4:8]
  hi=torch.where(wt!=0,ix,-1).amax(1)
  m=(hi>=n)&(hi<n+2562)&((ix>=0)&(ix<n)&(wt!=0)).any(1)
  rows=rows[m];st=view(h.state)[0,rows];D=view(h.data)[0].T[rows]
  return dict(rows=rows,keys=view(h.keys)[0].T[rows],st=st,pkt=pkt[m],data=D,c=view(o.contact.compliance).reshape(-1)[rows],ct=view(o.contact.tangent_compliance).reshape(-1,2)[rows],X=be.trials[0].clone())
 def measure(t):
  pkt=t['pkt'];ix=pkt[:,:4].contiguous().view(torch.int32).long();wt=pkt[:,4:8]
  st=t['st'].double();N=torch.nn.functional.normalize(st[:,4:7],dim=1)
  X=(t['X'][ix.clamp_min(0)].double()*wt[:,:,None].double()).sum(1)
  D=t['data'].double();c=t['c'].double();ct=t['ct'].double().mean(1)
  dot=lambda a,b:(a*b).sum(1)
  L=dot(st[:,:3],N).relu();T=st[:,:3]-L[:,None]*N;R=L*D[:,12]
  g=dot(X,N)-D[:,15]+(c*inv*L).clamp_max(width)
  phi=torch.hypot(g,c*L)-g-c*L
  delta=X-D[:,:3];vel=300*(delta-dot(delta,N)[:,None]*N)
  speed=vel.norm(dim=1);ft=T.norm(dim=1)
  a=speed/300;b=ct*(R-ft);tphi=torch.hypot(a,b)-a-b
  gap=R*speed+dot(vel,T)
  return torch.stack([phi.square().mean().sqrt()*1e6,tphi.square().mean().sqrt()*1e6,gap.sum(),L.sum(),(L*speed).sum()/L.sum(),state.force().square().mean().sqrt(),phi.square().sum(),tphi.square().sum()]).tolist()
 def advance():
  be.load_proposal(proposal,enabled);be.solver_steps[0].copy_(recovery);be.advance(state.stage)
 proposal=torch.zeros_like(be.trials[0])[None];enabled=torch.ones(1,device='cuda',dtype=torch.bool)
 recovery=torch.zeros_like(proposal[0])
 def solve():
  o._reset_predictor(False);o.pcg.solve();line()
 def pcstep():
  for arr,clean in probe.assembly_scratch:arr.copy_(clean)
  h.order_rank.fill_(-1);h.control[0,3:4].fill_(1)
  for f in o.assembly.refresh:f()
  o.pcg.initialize();o.assembly()
  solve()
 def cpu(t):return {a:b.cpu() for a,b in t.items()}
 f=open('recovery/metrics.csv','w',buffering=1);wr=csv.writer(f)
 wr.writerow('frame outer model variant nfb tfb gap load slip rhs n2 t2'.split())
 select(300,300)
 for k in range(601,1201):
  pause_if_requested(torch.cuda.synchronize)
  tar[n:].copy_(targets[k]);status[:,2:].zero_()
  if k==601:
   start();step();step();gf=capture(step);gs=capture(start);gc=capture(o.commit_frame)
  else:gs.replay()
  for j in range(3 if k==601 else 1,16):
   if k%10!=5 or j not in (1,5,15):
    gf.replay();continue
   transfer(False)
   for model in (160,300):
    transfer(True);select(model,model);gf.replay()
    assert state.result[0].item()
    dx=state.hist.last_update[0].clone();rhs=state.force()[0].clone();post=contact()
    wr.writerow([k,j,model,'nn',*measure(post)])
    for factor in [1.,0.5,1.5,2.]:
     transfer(True);proposal[0,:n].copy_(dx);recovery[:n].copy_(dx*factor)
     if k==605 and j==1 and model==160 and factor==1.:
      advance();ga=capture(advance)
     else:ga.replay()
     assert not status[0,2].item() and not diag.any().item(),(k,j,model,factor)
     t=contact()
     assert (t['X'][:n]-post['X'][:n]).abs().max()<1.e-6
     wr.writerow([k,j,model,str(factor),*measure(t)])
   transfer(True);gf.replay()
  gc.replay()
  assert not status[0,2].item() and not diag.any().item() and state.result[0].item(),k
  if k%50==5:print(k,flush=True)
 f.close()
if __name__=='__main__':
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):run(300)
