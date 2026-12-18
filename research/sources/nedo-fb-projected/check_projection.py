import torch,math
from training.nedo_fb.model import Projected,projected_update,measured_scale
from training.nedo_fb.triton_graph import SymmetricTritonGraph
torch.manual_seed(317)
D='cuda'
for dtype in (torch.float64,torch.float32):
    p=torch.randn(8,1089,3,dtype=dtype,device=D,requires_grad=True)
    g=torch.randn_like(p)
    w=20+30*torch.rand_like(p[...,:1])
    b=torch.rand(8,1,1,dtype=dtype,device=D)
    d=projected_update(p,g,w,b)
    dot=lambda x,y:(x*y).sum((1,2),True)
    err=(dot(p,g+w*d)-(1.-b)*dot(p,g)).abs().max()
    assert err < (1e-10 if dtype==torch.float64 else 1e-4)
    for f in [1e-3,-2,10,1000]:
        ref=projected_update(p*f,g,w,b)
        torch.testing.assert_close(d,ref,atol=1e-8,rtol=1e-5)
    z=projected_update(p*0,g,w,b)
    assert not z.any() and not projected_update(p,g*0,w,b).any()
    assert (dot(d,g)<=0).all()
    loss=(d*torch.randn_like(d)).sum()
    gp,=torch.autograd.grad(loss,p)
    rad=(dot(gp,p).abs()/(p.norm(dim=(1,2),keepdim=True)*gp.norm(dim=(1,2),keepdim=True))).max()
    print(dtype,'inertia identity max',err.item(),'radial fraction',rad.item())
    if dtype==torch.float64:
        pp=p[:2,:6].detach().requires_grad_()
        assert torch.autograd.gradcheck(lambda a,beta:projected_update(a,g[:2,:6],w[:2,:6],beta),(pp,b[:2].requires_grad_()))
B,N=8,1089
i=torch.arange(B*N,device=D);j=i//N*N+(i+1)%N
graph=SymmetricTritonGraph.build(torch.stack([torch.cat([i,j]),torch.cat([j,i])]),B*N)
net=Projected().to(D)
with torch.no_grad():
    net.direction_head[-1].weight.normal_(std=.02)
    net.scale_head[-1].weight.normal_(std=.02)
h=net.initial_history(g)
def run(history,gradient):
    d=net(gradient=gradient,history=history,graph=graph,pinned=torch.zeros(N,dtype=torch.bool,device=D),inertia=w)
    return d,net.commit(history,gradient,d.detach(),torch.ones(B,dtype=torch.bool,device=D),None)
d,h1=run(h,g);d2,h2=run(h1,g*.7)
orig=net.forward.__globals__['projected_update']
net.forward.__globals__['projected_update']=lambda p,g,w,b:orig(10*p,g,w,b)
r,rh=run(h,g);r2,rh2=run(rh,g*.7)
for a,b in [(d,r),(d2,r2),(h1,rh),(h2,rh2)]:torch.testing.assert_close(a,b,rtol=2e-5,atol=5e-6)
print('10x p d1/history/d2 max',*(float((a-b).detach().abs().max()) for a,b in [(d,r),(h1,rh),(d2,r2)]))
net.forward.__globals__['projected_update']=orig
assert torch.equal(run(h,g)[0]*2,run(h,g*2)[0])
print('cold force x2 produces exactly double d')
