from sphere_run import *
import arena,csv
from slip_diag import Meter
@torch.no_grad()
def run():
 cfg=SimulationCfg(dt=1/300,sweeps=1)
 cfg.solver.inner=8;cfg.solver.linesearch=True;cfg.solver.hybrid_dat_coordinates='auto'
 area=arena.Area()
 with area:probe=Probe(clip,300,p.margin,gap=p.gap,fb_width=p.fb_width,material=ShellMaterial(thickness=th,young=E,density=400.,bending_modulus=D),stiffness=p.stiffness,friction=p.friction,check_assembly=False,hybrid_dat='auto',cold_reseed=True,quadratic=True,solver_cfg=cfg)
 w,o=probe.world,probe.owner
 seed=np.load(out/'settled.npz')
 w.set_kinematics(seed['q'],seed['v']);w.set_targets(np.concatenate([x,bodies[601]]))
 view=torch.from_dlpack
 tar,status,diag=map(view,(w.target,o.integration.status,o.assembly.data.diagnostic))
 targets=torch.tensor(bodies,device='cuda')
 line=o.linesearch;o.linesearch=None
 net=LearnedOptimizer().cuda().eval()
 net.load_state_dict(torch.load('../official_fb/train/weights_500000.pt',map_location='cpu',weights_only=True)['network'])
 net.forward=torch.compile(net.forward,fullgraph=True,dynamic=False,options={'triton.cudagraphs':False})
 state=fb.WorldBatch([AcceptedSample('sphere',p,{'frame':0},probe)],net,1)
 state.use_secant=False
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
 def measure(method,j):
  rows=view(h.rows)[0,:status[0,1].item()].long();rows=rows[rows>=0]
  pkt=view(o.assembly.contact_inputs)[0,rows]
  ix=pkt[:,:4].contiguous().view(torch.int32).long();wt=pkt[:,4:8]
  hi=torch.where(wt!=0,ix,-1).amax(1)
  m=(hi>=n)&(hi<n+2562)&((ix>=0)&(ix<n)&(wt!=0)).any(1)
  rows=rows[m];st=view(h.state)[0,rows].double();N=torch.nn.functional.normalize(st[:,4:7],dim=1)
  X=(be.trials[0][ix[m].clamp_min(0)].double()*wt[m,:,None].double()).sum(1)
  D=view(h.data)[0].T[rows].double()
  c=view(o.contact.compliance).reshape(-1)[rows].double()
  ct=view(o.contact.tangent_compliance).reshape(-1,2)[rows].double().mean(1)
  dot=lambda a,b:(a*b).sum(1)
  L=dot(st[:,:3],N).relu()
  T=st[:,:3]-L[:,None]*N
  R=L*D[:,12]
  g=dot(X,N)-D[:,15]+(c*inv*L).clamp_max(width)
  phi=torch.hypot(g,c*L)-g-c*L
  delta=X-D[:,:3];vel=300*(delta-dot(delta,N)[:,None]*N)
  speed=vel.norm(dim=1);ft=T.norm(dim=1)
  a=speed/300;b=ct*(R-ft)
  tphi=torch.hypot(a,b)-a-b
  power=dot(vel,T)
  gap=R*speed+power
  data=torch.stack([L,ft,R,g,phi,speed,tphi,power,gap,c,ct],1).cpu().numpy()
  assert np.isfinite(data).all()
  records[f'{k}_{method}_{j}']=data
  if method:records[f'rhs_{k}_{method}_{j}']=state.force().square().mean().sqrt().item()
  return torch.cat((X,st,N,c[:,None],ct[:,None]),1)
 def pcg():o.solve_outer();o.prepare_outer(0)
 records={}
 saved=np.load('rollout/PCG5x8_settled.npz')['q']
 for k in range(605,1201,10):
  pause_if_requested(torch.cuda.synchronize)
  X=np.concatenate([saved[k-2],bodies[k-1]]);Y=np.concatenate([saved[k-3],bodies[k-2]])
  clip.state=X,(X-Y)*300,np.concatenate([x,bodies[k]])
  def reset():
   probe.prepare(k);state.prepare([0],[0])
  reset()
  if k==605:
   step();step();gf=capture(step);reset()
  transfer(False)
  for method in (0,'FB500'):
   transfer(True)
   if method:
    o.linesearch=None
   else:
    o.linesearch=line
    for arr,clean in probe.assembly_scratch:arr.copy_(clean)
    h.order_rank.fill_(-1);h.control[0,3:4].fill_(1)
    for f in o.assembly.refresh:f()
    o.pcg.initialize();o.assembly()
   now=measure(method,0)
   ix0=view(h.rows)[0,:status[0,1].item()].long();ix0=ix0[ix0>=0]
   start_state=[be.trials[0],view(h.keys)[0].T[ix0],view(h.state)[0,ix0],view(h.data)[0].T[ix0],view(o.assembly.contact_inputs)[0,ix0,:8],now]
   if method==0:snap=[a.clone() for a in start_state]
   else:
    for a,b in zip(start_state,snap):torch.testing.assert_close(a,b,rtol=0,atol=0,equal_nan=True)
    np.testing.assert_array_equal(records[f'{k}_0_0'],records[f'{k}_FB500_0'])
   for j in range(1,16):
    if method:gf.replay()
    elif k==605 and j<=2:
     pcg()
     if j==2:gpc=capture(pcg)
    else:gpc.replay()
    assert not status[0,2].item() and not diag.any().item() and (not method or state.result[0].item()),(k,method,j)
    measure(method,j)
   assert not status[0,2].item() and not diag.any().item() and (not method or state.result[0].item())
   o.linesearch=None
  if k%100==5:print(k,flush=True)
 np.savez('fixed60/contact.npz',**records)
if __name__=='__main__':
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):run()
