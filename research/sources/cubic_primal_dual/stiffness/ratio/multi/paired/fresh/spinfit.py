from models import loadnet,allpaths
from stable import *
from features import feature
import stable,nedo,numpy as np
dest=Path(__file__).resolve().parent
hard=sys.argv[1]=='hard'
assert ('hard_src' in nedo.__file__)==hard
print(nedo.__file__)
# Positive material proxy from stable.py; add the normal barrier's Hessian
# and the matching lagged friction curvature from hard_src.
def hardcontact(n,gap,dx,rad,K,mu):
 h=.5*rad
 t=(h-gap).clamp_min(0)
 assert not (gap<=0).any(),(float(gap.min()),rad)
 log=(gap/h).clamp_max(1).log()
 extra=K*t*(t/gap-2*log)
 curv=K*(4*t/gap+(t/gap)**2-2*log)
 hit[0]+=(gap<h).sum()
 slip=dx-dot(dx,n)*n;r=norm(slip);u=slip/r.clamp_min(1.e-20)
 eps=P.friction_eps*P.dt;rho=(r/eps).clamp_max(1)
 a=torch.where(r<eps,(2-rho)/eps,1/r.clamp_min(eps));b=2*(1-rho)/eps
 nn=outer(n,n)
 return base_contact(n,gap,dx,rad,K,mu)+curv[...,None]*nn+(mu*extra)[...,None]*(a[...,None]*(I-nn)+(b-a)[...,None]*outer(u,u))
base_contact=stable.contact
if hard: stable.contact=hardcontact
active=os.getenv('ACTIVE')=='1'
if active:
 sys.path.insert(0,str(dest.parents[5]/'contact3/official_spin_audit/balance'))
 import run as audit
 q=audit.native(np.load(audit.base/'rollout/PCG5x8_settled.npz')['q'])
 init=torch.from_numpy(np.load(dest.parents[5]/'nedo-cubic-capacity/contraction/init.npy')).to(device)
 frames=list(range(605,1201,10))
for key in sys.argv[2:]:
 w.network=loadnet(key,LearnedOptimizer,device)
 w._fused_cache=None;w.iteration_graph=None
 for k in frames:
  f=dest/('active' if active else '.')/f'{sys.argv[1]}_{key}_{k}.npy'
  if f.exists():continue
  if active:
   x=q[k-2].clone();v=(q[k-2]-q[k-3])*300
   state=audit.setup(x,v,audit.u(k))
   audit.at(state,init[frames.index(k)].clone())
  else:state=load(k)
  hit=torch.zeros(1,device=device,dtype=torch.long)
  state.history=w.network.initial_history(state.positions[None])
  data=[]
  for it in range(15 if active else 50):
   x=state.candidate
   ins=w.network_inputs(state,x);r=-ins['gradient'][0]
   upd,hist=w.network_update(ins)
   A,H,G,ix,C=system(state)
   for idx,K in ((F,H),(B,G),(ix,C)):
    l=idx.shape[1]
    blocks=K.view(len(idx),l,3,l,3).diagonal(dim1=1,dim2=3).movedim(-1,1)
    A.index_add_(0,idx.flatten(),blocks.reshape(-1,3,3))
   j=r/A.diagonal(dim1=1,dim2=2)
   b=mul(torch.linalg.inv_ex(A)[0],r)
   out=w.evaluate_update(state,audit.u(k) if active else ctl(k),upd,hist,compute_energy=False)
   w.accept(state,out)
   data.append(torch.stack([r,upd[0],j,b,state.candidate-x]))
  data=torch.stack(data)
  Z,names=feature(data[:,:4].contiguous(),w.graph)
  assert torch.isfinite(Z).all()
  np.save(f,Z.cpu().numpy())
  err=(data[:,1]-data[:,4]).flatten(1).norm(dim=1)/data[:,1].flatten(1).norm(dim=1)
  print(key,k,int(hit),err.median().item(),err.max().item())
