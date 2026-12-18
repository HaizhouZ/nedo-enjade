import math,torch
from training.nedo_fb.model import RegularizedBranch,LinearAblation
from training.nedo_fb.protocol import config
from training.nedo_fb.triton_graph import SymmetricTritonGraph
device='cuda'
torch.manual_seed(317)
for n in [1,1089,23059]:
    radius=1.25 if n==1 else .2*math.sqrt(3*n)
    x=torch.randn((8,n,3),device=device,dtype=torch.float64,requires_grad=True)
    v=torch.randn_like(x)
    v[0]=0
    y=RegularizedBranch.apply(x,radius)
    grad,=torch.autograd.grad(y,x,v)
    assert torch.equal(y,x)
    norm=v.norm(dim=(1,2),keepdim=True)
    active=norm>0
    def surrogate(t):
        return torch.where(active,(t*v/norm.clamp_min(1e-12)).sum((1,2),keepdim=True)+.5*t.square().sum((1,2),keepdim=True)/radius,0.).sum()
    ref,=torch.autograd.grad(surrogate(x),x)
    torch.testing.assert_close(grad,ref,atol=2e-13,rtol=1e-12)
    assert torch.all((grad*x).sum((1,2))[1:]>0)
    print(n,'VJP max error',float((grad-ref).abs().max()),'inactive sample',float(grad[0].abs().max()))
b,n=8,1089
i=torch.arange(b*n,device=device)
j=(i+1)%n+n*(i//n)
graph=SymmetricTritonGraph.build(torch.stack([torch.cat([i,j]),torch.cat([j,i])]),b*n)
e=LinearAblation(config('forget')).cuda()
with torch.no_grad():
    e.direction_head[-1].weight.normal_(std=.05)
    e.scale_head[-1].weight.normal_(std=.05)
m=LinearAblation(config('reg')).cuda()
m.load_state_dict(e.state_dict())
g=torch.randn(b,n,3,device=device)
h=torch.randn(b,n,10,device=device)
h[...,3:6]*=1e-4
h[...,6:9]-=9.
h[...,9]=1.
kw=dict(gradient=g,history=h,pinned=torch.zeros(n,device=device,dtype=torch.bool),graph=graph)
y=m(**kw)
assert torch.equal(y,e(**kw))
y.sum().backward()
assert all(p.grad.isfinite().all() for p in m.parameters())
print('same weights and histories, bitwise equal forward, finite gradients')
