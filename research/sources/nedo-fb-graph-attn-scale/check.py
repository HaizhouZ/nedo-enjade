import fb,torch
from learned_rms import *
from nedo.nn.network import MeshGraph
torch.manual_seed(317)
device='cuda'
n=7;b=2
ids=torch.arange(b*n,device=device).view(b,n)
ei=torch.stack([ids.flatten(),ids.roll(1,1).flatten()])
edges=torch.cat([ei,ei.flip(0)],1)
graph=MeshGraph.build(edges,b*n)
prepare_edges(graph)
q,k,v=[torch.randn(b*n,4,t,device=device,requires_grad=True) for t in [4,4,12]]
y=local_mix(q,k,v,graph)
mask=torch.eye(b*n,dtype=torch.bool,device=device);mask[edges[1],edges[0]]=True
sim=torch.einsum('ihd,jhd->hij',q.double(),k.double())*.5
a=sim.masked_fill(~mask,-torch.inf).softmax(-1)
r=torch.einsum('hij,jhd->ihd',a,v.double())
g=torch.randn_like(y)
gy=torch.autograd.grad((g*y).sum(),(q,k,v));gr=torch.autograd.grad((g*r).sum(),(q,k,v))
err=[float(((x.double()-ref).norm()/ref.norm()).detach()) for x,ref in zip((y,*gy),(r,*gr))]
print('relative errors forward q k v',err)
assert max(err)<3e-6
assert torch.autograd.gradcheck(radial,(torch.randn(2,48,device=device,dtype=torch.double,requires_grad=True),),fast_mode=True)
zero=torch.zeros(1,48,device=device,requires_grad=True)
assert torch.equal(torch.autograd.grad(radial(zero).sum(),zero)[0],torch.ones_like(zero))
net=LearnedOptimizer().cuda()
with torch.no_grad():
 net.direction_head[-1].weight.normal_(std=.01);net.scale_head[-1].weight.normal_(std=.01)
raw=torch.randn(b,n,3,device=device)*.01
hist=net.initial_history(raw)
def step(x):return net(gradient=x,history=hist,pinned=torch.zeros(n,dtype=torch.bool,device=device),graph=graph)[0]
d=step(raw)
d.backward(torch.randn_like(d))
assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())
raw[1]*=2
torch.testing.assert_close(step(raw)[0],d[0],rtol=1e-5,atol=1e-10)
print('passed',net.attention_stats(True))
