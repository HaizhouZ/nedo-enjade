import torch
from graph_policy import residual_readout
torch.manual_seed(317)
for dtype in (torch.float32,torch.float64):
    v=torch.randn(16384,3,dtype=dtype)
    v[0]=0
    raw=(torch.randn_like(v)*torch.logspace(-7,7,len(v))[:,None]).requires_grad_()
    z=residual_readout(v,raw)
    delta=(z-.5*v).norm(dim=-1)
    assert (delta<=.45001*v.norm(dim=-1)).all()
    assert not z[0].count_nonzero()
    q=.5*z.square().sum(-1)-(z*v).sum(-1)
    print(dtype,'maximum upper-model ratio',float((q[1:]/v[1:].square().sum(-1)).max().detach()))
    assert (q<=-.0237*v.square().sum(-1)).all()
    q.sum().backward()
    assert raw.grad.isfinite().all()
    assert (residual_readout(v*1000,raw.detach()*1000)-z*1000).norm()/z.norm()/1000<1.e-6
print('ok')
