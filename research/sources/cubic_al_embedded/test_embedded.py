import os,torch,json
from pathlib import Path
import fb,enjade
from enjade.common.fields import Field
assert Path(enjade.__file__).resolve().is_relative_to(Path('.enjade-training').resolve())
view=torch.from_dlpack
def dot(x,y):return (x*y).sum(-1)
def check(force,n,slip,mu,scale=None):
 n=n.double()
 u=slip.double();u=u-n*dot(n,u)[:,None]
 r=u.norm(dim=1)
 raw=force.double()
 load=dot(raw,n)
 a=load.clamp_min(0.) if scale is None else scale
 z=(r*30000.).clamp_max(1.)
 target=-u*(mu*a*z*(2-z)/r.clamp_min(1e-30))[:,None]
 target-=n*dot(target,n)[:,None]
 t=raw-n*load[:,None]
 return torch.stack([(t-target).square().sum(),target.square().sum(),((r<1/30000)&(a>0)).sum(),((r>=1/30000)&(a>0)).sum()])
def test():
 cfg=fb.load_train_config(Path(os.environ['O'])/'train.yaml')
 gen=torch.Generator().manual_seed(cfg.seed);torch.manual_seed(cfg.seed)
 net=fb.runner.LearnedOptimizer(**cfg.to_dict()['network']).cuda().train()
 pool=fb.Pool(cfg,net,torch.device('cuda:0'),gen)
 w=pool.world
 out=[[],[]]
 for j in range(5):
  for i,o in enumerate(w.owners[:8]):
   I=view(o.integration.integers)[0];h=o.contact.history
   x=view(o.integration.trial).view(-1,3)
   ix=view(h.rows)[0,:int(view(o.integration.status)[0,1])].long()
   ix=ix[ix>=0];ix=ix[view(o.contact.compliance).flatten()[ix]>0]
   data=view(h.data)[0].T[ix];n=view(h.state)[0,ix,4:7]
   p=view(o.assembly.contact_inputs)[0,ix]
   ids=p[:,:4].contiguous().view(torch.int32).long().clamp_min(0)
   def gather(v):
    z=torch.zeros_like(data[:,:3])
    for k in range(4):z=torch.addcmul(z,v[ids[:,k]],p[:,4+k:5+k])
    return z
   y=gather(x)
   out[0].append(check(p[:,8:11],n,y-data[:,:3],data[:,12]))
   # Probe recovery without committing or accepting this scratch displacement.
   if j==4:
    d=torch.randn_like(x)*.00005;d[w.n:].zero_()
    w.backend.soft_steps[i].copy_(d); w.backend.solver_steps[i].copy_(d)
    o._reset_predictor(False)
    for fn in o.contact_recovery.calls:fn()
    rec=view(o.assembly.contact_inputs)[0,ix,17:20]
    out[1].append(check(rec,n,y+gather(d)-data[:,:3],data[:,12]))
  ok,finite,*_=w.run(list(range(8)))
  assert all(ok) and finite
 assert w.capture is not None
 for k,r in zip(('input','recovery'),out):
  a,b,s,h=torch.stack(r).sum(0).tolist()
  print(k,'relative tangent force error', (a/b)**.5,'smooth',int(s),'saturated',int(h))
  assert b>0 and s>0 and h>0 and (a/b)**.5<.005
 print('graph replay, finite gradients, force and recovered multiplier OK')
with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):test()
