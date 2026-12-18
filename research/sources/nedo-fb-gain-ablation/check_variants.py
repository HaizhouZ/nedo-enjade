import sys
import torch
from training.nedo_fb.variants import Variant
from training.nedo_fb.gain import MultiplicativeGNN, balanced_vjp, node_context
sys.path.insert(0,'../nedo-fb-scale-goal/multiplicative')
from check import Mesh
torch.set_num_threads(1)
for name in ('base','global','temporal','both'):
    torch.manual_seed(317)
    net=(Variant(name) if name!='base' else MultiplicativeGNN()).double()
    b=3
    graph=Mesh(torch.float64,b)
    pinned=torch.arange(8)==5
    f=torch.randn(b,8,3,dtype=torch.float64)
    h=torch.randn_like(net.initial_history(f))
    q=node_context(torch.randn(b,8,4,dtype=f.dtype))
    def call(x,hist,trace=False):
        return net(gradient=x,history=hist,q=q,graph=graph,root=graph.root,pinned=pinned,trace=trace)
    d,views=call(f,h,True)
    torch.testing.assert_close(d,call(f,h))
    torch.testing.assert_close(10*d,call(f*10,h*10))
    assert ((d*f).sum((1,2))<0).all()
    assert call(f*0,h).count_nonzero()==0
    grad=torch.randn_like(d)
    _,raw,_=balanced_vjp(d,views,grad)
    for j in range(b):
        y=call(f,h)
        ref=torch.cat([p.flatten() for p in torch.autograd.grad(y[j],net.parts(),grad[j])])
        torch.testing.assert_close(ref,raw[j],rtol=1e-9,atol=1e-15)
    g=f.clone()
    g[1,7] += 10
    dy=call(g,h)-call(f,h)
    assert dy[0].count_nonzero()==0
    assert bool(dy[1,0].norm()>0)==(name in ('global','both'))
    print(name, sum(p.numel() for p in net.parameters()), net.bounds()[1].item(), 'pass')
