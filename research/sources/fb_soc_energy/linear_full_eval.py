from evaluate import *
from native_ls import NativeSearch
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
 line=o.linesearch
 net=LearnedOptimizer().cuda().train()
 net.load_state_dict(torch.load('train/weights_500000.pt',map_location='cpu',weights_only=True)['network'])
 net.forward=torch.compile(net.forward,fullgraph=True,dynamic=False,options={'triton.cudagraphs':False})
 state=fb.WorldBatch([AcceptedSample('sphere',p,{'frame':0},probe)],net,1)
 state.search=NativeSearch(o,probe)
 be=state.backend;h=o.contact.history
 stats=torch.zeros(5,device='cuda')
 def step():
  state.step(False)
  q,_,work,a,b,r=state.local.score(state,state.force())
  stats.copy_(torch.cat([q,work,a+b,r.square().sum(-1).mean(1).sqrt(),state.force().square().sum(-1).mean(1).sqrt()]))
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
  allN=view(h.state)[0,rows,4:7].double()
  allX=(be.trials[0][ix.clamp_min(0)].double()*wt[:,:,None].double()).sum(1)
  hard=(view(h.data)[0,15,rows].double()-(allN*allX).sum(1)-width).relu()
  extra[:]=[hard.square().sum().item(),hard.max().item(),(hard>1e-5).sum().item()]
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
 old=np.load("fixed60_full/contact.npz")
 summaries=[];extra=[]

 import linear_input
 for tag,path in [('clip','train/weights_500000.pt'),('linear','linear500k/weights_500000.pt')]:
  if tag=='linear':linear_input.activate()
  print('eval',tag,flush=True)
  net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['network'])
  records={}
  for k in range(605,1201,10):
   pause_if_requested(torch.cuda.synchronize)
   X=np.concatenate([saved[k-2],bodies[k-1]]);Y=np.concatenate([saved[k-3],bodies[k-2]])
   clip.state=X,(X-Y)*300,np.concatenate([x,bodies[k]])
   def reset():
    probe.prepare(k);state.prepare([0],[0])
   reset()
   if k==605:
    step();step();gf=capture(step);reset();state.search.steps.zero_();state.search.err.zero_()
   method='multisecant'
   measure(method,0)
   op=state.local.contacts[o]
   op.old.zero_();op.keys.zero_();op.z.zero_()
   q,_,work,a,b,r=state.local.score(state,state.force())
   summaries.append([tag,k,0,*torch.cat([q,work,a+b,r.square().sum(-1).mean(1).sqrt(),state.force().square().sum(-1).mean(1).sqrt()]).tolist(),*extra])
   x0=records[f'{k}_multisecant_0'];y0=old[f'{k}_FB500_0']
   def sort(x):return x[np.lexsort(x.T)]
   # The cold-start forces change by construction. Compare unshifted
   # gap, slip, and the two compliances on the same trial geometry.
   def geometry(a):
    return sort(np.c_[a[:,3]-np.minimum(inv*a[:,9]*a[:,0],width),a[:,5],a[:,9:11]].round(10))
   np.testing.assert_allclose(geometry(x0),geometry(y0),atol=1.e-8,rtol=1.e-6)
   for j in range(1,16):
    gf.replay()
    if status[0,2].item() or diag.any().item() or not state.result[0].item():
     print('failed',k,j,status.tolist(),diag.tolist(),flush=True)
     raise RuntimeError("failed step")
    measure(method,j)
    summaries.append([tag,k,j,*stats.tolist(),*extra])
   if k%100==5:print(k,flush=True)
  state.search.report()
  np.savez(f'linear500k/{tag}_contacts.npz',**records)
  with open('linear500k/ablation.csv','w') as f:
   wr=csv.writer(f);wr.writerow(['model','frame','round','contact_objective_J','contact_work_J','soc_J','force_rms_N','cond_rms_N','hard_sq','hard_max','count']);wr.writerows(summaries)
if __name__=='__main__':
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):run()
