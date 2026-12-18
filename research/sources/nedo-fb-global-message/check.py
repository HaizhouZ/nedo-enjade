from pathlib import Path
import fb
import torch
from learned_rms import LearnedOptimizer, spatial_message
from only_rms import LearnedOptimizer as Reference
from triton_graph import SymmetricTritonGraph
torch.manual_seed(317)
net=LearnedOptimizer().cuda()
base=Reference().cuda()
def load(path):
    return torch.load(path,map_location='cuda',weights_only=True)['network']
old=Path('../nedo-fb-attention-rms/attention/run')
initial=load(old/'initial.pt')
assert all(torch.equal(t,net.state_dict()[name]) for name,t in initial.items())
weights=load(old/'weights_150000.pt')
base.load_state_dict(weights)
missing,unexpected=net.load_state_dict(weights,strict=False)
assert not unexpected and set(missing)=={'value_proj.weight','global_out.weight'}
assert sum(p.numel() for p in net.parameters())-sum(p.numel() for p in base.parameters())==1536
B,N=8,53
idx=torch.arange(B*N,device='cuda').view(B,N)
edges=torch.stack((idx.flatten(),idx.roll(1,1).flatten()))
graph=SymmetricTritonGraph.build(torch.cat([edges,edges.flip(0)],dim=1),B*N)
raw=torch.randn(B,N,3,device='cuda')
mask=torch.zeros(N,device='cuda',dtype=torch.bool)
hist=net.initial_history(raw)
hist.last_gradient.copy_(.25*raw)
def step(model,a):return model(gradient=a,history=hist,pinned=mask,graph=graph)[0]
dx=step(net,raw)
ref=step(base,raw)
print('initial max abs vs RMS-only, nonzero heads',float((dx-ref).detach().abs().max()))
torch.testing.assert_close(dx,ref,rtol=0,atol=0)
grad=torch.randn_like(dx)
dx.backward(grad);ref.backward(grad)
assert net.global_out.weight.grad.norm()>0 and net.value_proj.weight.grad.norm()==0
for name,p in base.named_parameters():
    torch.testing.assert_close(p.grad,dict(net.named_parameters())[name].grad,atol=1e-6,rtol=1e-5)
with torch.no_grad():net.global_out.weight.normal_(std=.04)
net.zero_grad()
dx=step(net,raw)
dx.backward(grad)
assert all(torch.isfinite(p.grad).all() and p.grad.norm()>0 for p in [net.value_proj.weight,net.global_out.weight,net.normalizer.qk.weight])
modified=raw.clone();modified[-1]*=30.
assert torch.equal(dx[:-1],step(net,modified)[:-1])
q,k=[torch.rand(B,N,8,device='cuda',requires_grad=True) for _ in range(2)]
v=torch.randn_like(q,requires_grad=True)
den=q.bmm(k.transpose(1,2).bmm(torch.ones_like(v[:,:,:1])))
fast=spatial_message(q,k,v,den)
a=q.double()@k.double().transpose(1,2)
dense=(a@v.double())/a.sum(2,keepdim=True)
g=torch.randn_like(fast)
gg=torch.autograd.grad((g*fast).sum(),(q,k,v))
dg=torch.autograd.grad((g*dense).sum(),(q,k,v))
errs=[float(((x.double()-y).norm()/y.norm()).detach()) for x,y in zip((fast,*gg),(dense,*dg))]
print('relative errors for output, Q/K/V VJP',errs)
assert max(errs)<2e-5
print('pass',net.attention_stats(True))
