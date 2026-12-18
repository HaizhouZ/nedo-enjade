import fb, os,torch,json
import enjade
from enjade.common.fields import Field
from pathlib import Path
from nedo.train import runner
import numpy as np
assert Path(enjade.__file__).resolve().is_relative_to(Path('.enjade-training').resolve())
view=torch.from_dlpack
def dot(x,y):return (x*y).sum(-1)
def response(p,old,rho,width,inv):
 shift=torch.minimum(width,rho*old)
 gap=shift-p
 c=rho/inv
 active=gap<=old*c
 a=active.double()
 phi=-torch.minimum(gap,old*c)
 den=torch.where(active,rho,(1+inv)*c)
 soft=(phi-den*(width/rho-old)-a*(width-shift)<0)&(width>0)
 phi=phi+a*(shift-torch.where(soft,rho*old,width))
 den=den+soft*a*rho
 return old+phi/den,a/den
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
 assert abs(int(I[Field.contact_normal_form]))==1
 nf,kk=response(depth.double(),incoming.double(),(q*c).double(),I[Field.mesh_width].view(torch.float32).double(),q.double())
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
  assert (f-r).norm()/r.norm()<.002 and (k-s).norm()/s.norm()<.002
  if j==4:
   assert int((old>0).sum())>0

  ok,finite,*_=w.run(ks)
  print('step',sum(ok),finite,'norm',float(torch.stack(torch._foreach_norm([p.grad for p in net.parameters()])).norm()))
  assert all(ok) and finite
 assert w.capture is not None
 print("graph replay and finite gradients OK")
if __name__=='__main__':

 with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):main()
