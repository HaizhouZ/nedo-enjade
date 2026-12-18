from evaluate import *
from sphere import z,q,v,x,n,zup,body
from enjade import SimulationCfg
import time
out=Path('rollout')
zz=np.load('../long_fb/full.npz')
for key in ['x','b','f']:assert np.array_equal(z[key],zz[key])
bodies=zup(zz['body'])
np.testing.assert_allclose(body,bodies[:len(body)],atol=1e-7)
import arena,csv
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
 net=LearnedOptimizer(initial_scale=1e-3).cuda().eval()
 net.load_state_dict(torch.load('train/weights_210000.pt',map_location='cpu',weights_only=True)['network'])
 net.forward=torch.compile(net.forward,fullgraph=True,dynamic=False,options={'triton.cudagraphs':False})
 state=fb.WorldBatch([AcceptedSample('sphere',p,{'frame':0},probe)],net,1)
 state.use_secant=True
 be=state.backend;h=o.contact.history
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
 records={}
 saved=np.load('rollout/PCG5x8_settled.npz')['q']
 old=np.load("fixed60/contact.npz")
 path=Path('eval/pcg_scale')
 from pcg_energy import fit
 states=[];state.pcg_targets=[]
 op=state.secants[0]
 def teach():
  op.save();o.solve_outer();o.prepare_outer(0);op.apply()
 for k in [605,755,905,1055,675,825,975,1125]:
  pause_if_requested(torch.cuda.synchronize)
  X=np.concatenate([saved[k-2],bodies[k-1]]);Y=np.concatenate([saved[k-3],bodies[k-2]])
  clip.state=X,(X-Y)*300,np.concatenate([x,bodies[k]])
  o.linesearch=None;probe.prepare(k);state.prepare([0],[0])
  o.linesearch=line
  for arr,clean in probe.assembly_scratch:arr.copy_(clean)
  h.order_rank.fill_(-1);h.control[0,3:4].fill_(1)
  for f in o.assembly.refresh:f()
  o.pcg.initialize();o.assembly()
  prev=torch.zeros_like(be.trials[0][:n]);d=torch.zeros_like(prev)
  for j in range(15):
   g=-be.baseline_rhs[0][:n].clone()
   if j==0:
    print('teacher',k,'rhs check',float((g+state.force()[0]).norm()/g.norm()))
    assert (g+state.force()[0]).norm()<1e-4*g.norm()
   states.append(torch.stack([g,prev,d]))
   base=be.trials[0][:n].clone()
   if k==605 and j<2:
    teach()
    if j==1:gt=capture(teach)
   else:gt.replay()
   d=be.trials[0][:n]-base
   prev=g+op.delta[:n]
   state.pcg_targets.append(d)
   assert not status[0,2].item() and not diag.any().item()
  measure(0,15)
  ref=old[f'{k}_0_15']
  print('PCG check',k,records[f'{k}_0_15'][:,0].sum(),ref[:,0].sum(),flush=True)
 o.linesearch=None
 fit(state,states,path)
 records={}
 for k in range(605,1201,10):
  pause_if_requested(torch.cuda.synchronize)
  X=np.concatenate([saved[k-2],bodies[k-1]]);Y=np.concatenate([saved[k-3],bodies[k-2]])
  clip.state=X,(X-Y)*300,np.concatenate([x,bodies[k]])
  def reset():
   probe.prepare(k);state.prepare([0],[0])
  reset()
  if k==605:
   step();step();gf=capture(step);reset()
  method='multisecant'
  measure(method,0)
  x0=records[f'{k}_multisecant_0'];y0=old[f'{k}_FB500_0']
  def sort(x):return x[np.lexsort(x.T)]
  np.testing.assert_array_equal(sort(x0),sort(y0))
  for j in range(1,16):
   gf.replay()
   if status[0,2].item() or diag.any().item() or not state.result[0].item():
    print('failed',k,j,status.tolist(),diag.tolist(),flush=True)
    raise RuntimeError("failed step")
   measure(method,j)
  if k%100==5:print(k,flush=True)
 np.savez('eval/pcg_scale/multisecant.npz',**records)
if __name__=='__main__':
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):run()
