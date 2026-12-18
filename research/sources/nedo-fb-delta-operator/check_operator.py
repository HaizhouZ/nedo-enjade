"""Independent numerical checks, with no optimizer or training data."""
import torch
from training.nedo_fb.model import DeltaOperator, update
from training.nedo_fb.triton_graph import SymmetricTritonGraph
torch.manual_seed(317)
args=tuple(torch.randn((2,*s),dtype=torch.float64,requires_grad=True) for s in [(3,6),(6,),(3,),(1,),(6,)])
assert torch.autograd.gradcheck(update,args)
s,k,v,b,q=(x.detach() for x in args)
k=torch.nn.functional.normalize(k,dim=-1)
b=b.sigmoid()
new,out=update(s,k,v,b,q)
mv=lambda m,x:(m@x.unsqueeze(-1)).squeeze(-1)
torch.testing.assert_close(out,mv(new,q))
torch.testing.assert_close(mv(new,k)-v,(1-b)*(mv(s,k)-v))
s2=torch.randn_like(s)
new2,_=update(s2,k,v,b,q)
assert ((new-new2).norm(dim=(-2,-1))<=(s-s2).norm(dim=(-2,-1))).all()
print("Delta rule double gradcheck, innovation identity, frozen-input contraction OK")
B,N=8,1089
dev="cuda"
net=DeltaOperator().cuda()
i=torch.arange(B*N,device=dev)
j=i//N*N+(i+1)%N
graph=SymmetricTritonGraph.build(torch.stack([torch.cat([i,j]),torch.cat([j,i])]),B*N)
pin=torch.zeros(N,dtype=torch.bool,device=dev)
pin[-1]=True
g=torch.randn(B,N,3,device=dev)
h=net.initial_history(g)
def run(x,h):
    return net(gradient=x,history=h,pinned=pin,graph=graph)
d=run(g,h)
assert not d.count_nonzero()
d.backward(torch.randn_like(d))
assert net.controller[-1].weight.grad[6:9].norm()>0
net.zero_grad(set_to_none=True)
with torch.no_grad():
    net.controller[-1].weight[6:].normal_(std=0.02)
d=run(g,h)
assert torch.isfinite(d).all() and not d[:,pin].count_nonzero()
d.backward(torch.randn_like(d))
grad=net.controller[-1].weight.grad
assert all(torch.isfinite(p.grad).all() for p in net.parameters())
assert all(x.norm()>0 for x in (grad[:6],grad[6:9],grad[9:]))
ok=torch.arange(B,device=dev)%2==0
with torch.no_grad():
    h1=net.commit(h,g,d,ok,pin)
    assert not h1.requires_grad and not h1[~ok].count_nonzero()
    torch.testing.assert_close(h1[ok,:-1,:3],-g[ok,:-1])
    torch.testing.assert_close(h1[ok,:-1,3:6],d[ok,:-1])
    assert h1[ok,:,6:24].count_nonzero()
    y=run(g,h1)
    h2=h1.clone()
    h2[...,:6]*=2.
    torch.testing.assert_close(run(2*g,h2),2*y,atol=1e-10,rtol=2e-5)
    assert not run(torch.zeros_like(g),h1).count_nonzero()
    assert torch.equal(net.commit(h1,g,d,~torch.ones_like(ok),pin),h1)
print("GPU one-hop graph forward/backward, zero response, scale x2, pinned, acceptance-only history OK")
