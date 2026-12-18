"""Check exact direct output, VJP, and transmission through a zero-residual node."""
import sys
import torch
from graph_policy import GraphPolicy
from triton_graph import SymmetricTritonGraph
torch.manual_seed(317)
net=GraphPolicy('mamba-row-soc').cuda()
if len(sys.argv)>1:
    data=torch.load(sys.argv[1],map_location='cpu',weights_only=True)
    assert data['graph_model']==net.model
    net.load_state_dict(data['network'])
edges=torch.tensor([[0,1,1,2],[1,0,2,1]],device='cuda')
g=SymmetricTritonGraph.build(edges,3)
r=torch.tensor([[[1.,-.5,1.5],[0.,0.,0.],[0.,0.,0.]]],device='cuda')
zero=torch.zeros_like(r)
D=torch.tensor([[[2.,3.,4.],[.3,.7,.2],[1.,1.,1.]]],device='cuda')
h=net.empty(1,3,r)
raw=[]
net.out.register_forward_hook(lambda m,x,y:raw.append(y))
y,state=net(r,zero,zero,D,g,h)
expected=raw[-1].reshape_as(r)*D.rsqrt()
torch.testing.assert_close(y,expected,atol=0,rtol=0)
assert y[0,1].norm()>0 and y[0,2].norm()==0
seed=torch.randn_like(y)
seed=seed/seed.norm()
vjp=torch.autograd.grad(y,raw[-1],seed)[0]
torch.testing.assert_close(vjp,(seed*D.rsqrt()/(r*D.rsqrt()).norm()).reshape_as(vjp),rtol=2e-6,atol=1e-7)
with torch.no_grad():
    net.out.weight.mul_(100)
    y2,_=net(r,zero,zero,D,g,h)
    torch.testing.assert_close(y2,100*y,rtol=2e-5,atol=1e-7)
    y3,_=net(zero,zero,zero,D,g,state)
    assert y3[0,1].norm()>0
print('direct readout VJP verified, neighbor norm',y[0,1].norm().item(),'history norm',y3[0,1].norm().item(),'readout gain',float((y2.norm()/y.norm()).detach()))
