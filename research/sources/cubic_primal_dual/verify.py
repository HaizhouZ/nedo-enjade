import fb, os,torch,json
import enjade
from enjade.common.fields import Field
from pathlib import Path
from nedo.train import runner
import numpy as np
assert Path(enjade.__file__).resolve().is_relative_to(Path('.enjade-training').resolve())
view=torch.from_dlpack
def dot(x,y):return (x*y).sum(-1)
def response(p,old,rho):
 a=5.e5
 u=(p+rho*old).clamp_min(0)
 y=2*u/(1+(1+4*a*rho*u).sqrt())
 return a*y*y,2*a*y/(1+2*a*rho*y)
def cpu():
 d=torch.linspace(-.003,.003,3001,dtype=torch.double)
 lam=5.e5*d.clamp_min(0)**2
 rho=torch.logspace(-10,-2,len(d),dtype=torch.double)
 f,k=response(d,lam,rho)
 torch.testing.assert_close(f,lam,atol=1.e-12,rtol=1.e-12)
 old=torch.ones_like(d)*1.25
 f,k=response(d,old,rho)
 eps=1.e-9
 fd=(response(d+eps,old,rho)[0]-response(d-eps,old,rho)[0])/(2*eps)
 print('fixed point and FD',float((fd-k).abs().max()))
 torch.testing.assert_close(fd,k,atol=3.e-5,rtol=1.e-6)
def inspect(o):
 I=view(o.integration.integers)[0];q=I[Field.fb_inverse].view(torch.float32)
 h=o.contact.history
 rows=view(h.rows)[0,:int(view(o.integration.status)[0,1])].long()
 rows=rows[rows>=0]
 x=view(o.integration.trial).view(-1,3)
 pkt=view(o.assembly.contact_inputs)[0,rows]
 data=view(h.data)[0].T[rows]
 st=view(h.state)[0,rows]
 c=view(o.contact.compliance).reshape(-1)[rows]
 assert not o.contact.area_enabled
 ids=pkt[:,:4].contiguous().view(torch.int32).long()
 wt=pkt[:,4:8]
 y=(x[ids.clamp(0,len(x)-1)]*wt[:,:,None]).sum(1)
 n=st[:,4:7]
 incoming=dot(st[:,:3],n).clamp_min(0.)
 depth=data[:,15]-dot(n,y)
 nf,kk=response(depth.double(),incoming.double(),(q*c).double())
 damp=(dot(y-data[:,:3],n)<0)&(nf>0)
 ref=(nf-damp*data[:,13]*dot(y-data[:,:3],n))*st[:,7]
 stiff=(kk+damp*data[:,13])*st[:,7]
 force=dot(pkt[:,8:11],n)
 H=pkt[:,11:17][:,[0,1,2,1,3,4,2,4,5]].view(-1,3,3)
 Kn=dot(n,(H@n[:,:,None])[:,:,0])
 mask=(c>0)&(n.norm(dim=1)>.99)&(depth.abs()>2e-7)
 return torch.stack((force[mask],ref[mask],Kn[mask],stiff[mask],incoming[mask],depth[mask]),1)
def main():
 cfg=fb.load_train_config(Path(os.environ['O'])/'train.yaml')
 torch.manual_seed(cfg.seed)
 gen=torch.Generator().manual_seed(cfg.seed)
 net=runner.LearnedOptimizer(**cfg.to_dict()['network']).cuda().train()
 pool=fb.Pool(cfg,net,torch.device('cuda:0'),gen)
 w=pool.world
 for j in range(5):
  ks=list(range(8))
  data=torch.cat([inspect(o) for o in w.owners[:8]])
  f,r,k,s,old,d=data.T
  print('mesh',j,len(data),int((r>0).sum()),'history',int((old>0).sum()),'max',data.amax(0).tolist(),'rel',float((f-r).norm()/r.norm()),float((k-s).norm()/s.norm()))
  ok,finite,*_=w.run(ks)
  print('step',sum(ok),finite,'norm',float(torch.stack(torch._foreach_norm([p.grad for p in net.parameters()])).norm()))
  assert all(ok) and finite
 assert w.capture is not None
if __name__=='__main__':
 cpu()
 with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):main()
