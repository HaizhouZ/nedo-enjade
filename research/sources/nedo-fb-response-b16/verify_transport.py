"""Check the exact Triton routine used by contact recovery and its VJP."""
import torch,triton
import triton.language as tl
from training.nedo_fb import fb
from training.nedo_fb.soc import transport,load3,dot
@triton.jit
def rotate(A,B,X,Y,OUT,ADJ):
    i=tl.program_id(0)*128+tl.arange(0,128)
    a=load3(A,3*i,1)
    b=load3(B,3*i,1)
    x=load3(X,3*i,1)
    y=load3(Y,3*i,1)
    r=transport(a,b,x,False)
    g=transport(a,b,y,True)
    for j in tl.static_range(3):
        tl.store(OUT+i*3+j,r[j])
        tl.store(ADJ+i*3+j,g[j])
torch.manual_seed(317)
n=16384
unit=lambda x:x/x.norm(dim=-1,keepdim=True)
a=unit(torch.randn(n,3,device='cuda'))
b=unit(torch.randn_like(a))
b[:1000]=a[:1000];b[1000:2000]=-a[1000:2000]
x=torch.randn_like(a);y=torch.randn_like(a)
z=torch.empty_like(a);v=torch.empty_like(a)
rotate[(n//128,)](a,b,x,y,z,v)
prod=lambda f,g:(f.double()*g.double()).sum(-1)
errors=[(prod(a,x)-prod(b,z)).abs(),(x.norm(dim=-1)-z.norm(dim=-1)).abs(),(prod(y,z)-prod(v,x)).abs()]
for e in errors:
 print('p99, max',e.float().quantile(.99).item(),e.max().item())
 assert torch.isfinite(e).all() and e.max()<1.e-4
# Independent, double precision Rodrigues rotation on ordinary matched normals.
i=prod(a,b)>-.9999
ad=unit(a[i].double());bd=unit(b[i].double());xd=x[i].double()
axis=torch.linalg.cross(ad,bd)
vx=torch.linalg.cross(axis,xd)
rd=xd+vx+torch.linalg.cross(axis,vx)/(1+prod(ad,bd)[:,None])
print('forward vs Rodrigues',float((rd-z[i]).abs().max()))
torch.testing.assert_close(z[i].double(),rd,rtol=5e-5,atol=5e-5)
print('PASS')
