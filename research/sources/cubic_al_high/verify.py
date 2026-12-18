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
 a=1.6e7
 u=(p+(old.clamp_min(0)/a).sqrt()).clamp_min(0)
 return a*u*u,2*a*u
def cpu():
 d=torch.linspace(-.003,.003,3001,dtype=torch.double)
 f,k=response(d,torch.zeros_like(d),None)
 torch.testing.assert_close(f,1.6e7*d.clamp_min(0)**2)
 old=torch.linspace(0.,4.,len(d),dtype=torch.double)
 torch.testing.assert_close(response(d*0,old,None)[0],old)
 assert response(d.clamp_max(0),old*0,None)[0].eq(0).all()
 f,k=response(d,old,None)
 eps=1.e-9
 def E(x):return 1.6e7/3*((x+(old/1.6e7).sqrt()).clamp_min(0)**3-(old/1.6e7)**1.5)
 fd=(E(d+eps)-E(d-eps))/(2*eps)
 kd=(response(d+eps,old,None)[0]-response(d-eps,old,None)[0])/(2*eps)
 torch.testing.assert_close(fd,f,atol=2e-8,rtol=1e-7)
 torch.testing.assert_close(kd,k,atol=3e-5,rtol=1e-6)
 print('FD E -> lambda, lambda -> stiffness',float((fd-f).abs().max()),float((kd-k).abs().max()))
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
def recover(w):
 rows=[]
 for i,o in enumerate(w.owners[:8]):
  h=o.contact.history
  x=view(o.integration.trial).view(-1,3)
  ix=view(h.rows)[0,:int(view(o.integration.status)[0,1])].long()
  ix=ix[ix>=0];ix=ix[view(o.contact.compliance).flatten()[ix]>0]
  data=view(h.data)[0].T[ix];st=view(h.state)[0,ix];n=st[:,4:7]
  p=view(o.assembly.contact_inputs)[0,ix]
  ids=p[:,:4].contiguous().view(torch.int32).long().clamp_min(0)
  def gather(v):
   z=torch.zeros_like(data[:,:3])
   for k in range(4):z=torch.addcmul(z,v[ids[:,k]],p[:,4+k:5+k])
   return z
  d=torch.randn_like(x)*.0001;d[w.n:].zero_()
  w.backend.soft_steps[i].copy_(d);w.backend.solver_steps[i].copy_(d)
  o._reset_predictor(False)
  for fn in o.contact_recovery.calls:fn()
  rec=view(o.assembly.contact_inputs)[0,ix,17:20]
  pen=data[:,15]-dot(n,gather(x)+gather(d))
  target=response(pen.double(),dot(n,st[:,:3]).double(),None)[0]*st[:,7]
  rows.append(torch.stack([dot(n,rec),target],1))
 a,b=torch.cat(rows).T
 err=(a-b).norm()/b.norm()
 print('GPU full step recovery',len(b),int((b>0).sum()),float(err))
 assert (b>0).any() and (b==0).any() and err<.002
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
  assert (f-r).norm()/r.norm()<.002 and (k-s).norm()/s.norm()<.002
  if j==4:
   assert int((old>0).sum())>0
   recover(w)
  ok,finite,*_=w.run(ks)
  print('step',sum(ok),finite,'norm',float(torch.stack(torch._foreach_norm([p.grad for p in net.parameters()])).norm()))
  assert all(ok) and finite
 assert w.capture is not None
 print("graph replay and finite gradients OK")
if __name__=='__main__':
 cpu()
 with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):main()
