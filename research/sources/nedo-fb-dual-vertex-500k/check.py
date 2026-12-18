import os
import torch, fb
from learned_rms import LearnedOptimizer, parallel_features, prepare_edges
from triton_graph import SymmetricTritonGraph
from training.triton_layer_norm import fuse_layer_norms

torch.manual_seed(int(os.environ['RMS_ARM'][4:]))
b,n=8,57
i=torch.arange(b*n,device='cuda').view(b,n)
e=torch.stack((i.flatten(),i.roll(1,1).flatten()))
extra=torch.stack((i[:,:1].expand(-1,12).flatten(),i[:,2:14].flatten()))
e=torch.cat((e,extra),dim=1)
e=torch.cat((e,e.flip(0)),dim=1)
g=SymmetricTritonGraph.build(e,n*b)
prepare_edges(g)
model=LearnedOptimizer().cuda()
fuse_layer_norms(model)
x=torch.randn(b,n,3,device='cuda')
pin=torch.zeros(n,dtype=torch.bool,device=x.device)
h=model.initial_history(x)
assert h.log_scale.shape==x.shape and h.log_scale.is_contiguous()
base=torch.load('../nedo-fb-dual-input-500k/seed317/run/initial.pt',map_location='cpu',weights_only=True)['network']
shared={name:val for name,val in model.state_dict().items() if name in base}
assert set(base)-set(shared)=={'pool_query'}
assert set(model.state_dict())-set(shared)=={'scale_qk.weight'}
assert all(torch.equal(base[key],val.cpu()) for key,val in shared.items())
print('identical initial tensors vs GPU0',len(shared))
h.last_update.normal_(std=1.e-4)
h.last_gradient.normal_()
x[0].zero_()
x[1,20:30]=0
x[2,0]*=1.e18
x[3]*=1.e-16
feat=parallel_features(x,h,pin,g)
assert feat.shape==(b,n,15) and torch.isfinite(feat).all()
a=torch.eye(b*n,dtype=torch.float64,device=x.device)
a[e[1],e[0]]=1.
r=x.double()
m=r.square().mean(-1,keepdim=True)
tiny=torch.finfo(x.dtype).tiny
G=m.mean(1,keepdim=True).sqrt().clamp_min(tiny)
L=((a@m.view(-1,1))/a.sum(1,keepdim=True)).view(b,n,1).sqrt()
L=torch.where(L>0,L,G)
ref=torch.cat((r/G,h.last_gradient/G,r/L,h.last_gradient/L,h.last_update/h.log_scale.double().exp()),-1)
ref=10*(ref/10).tanh()
torch.testing.assert_close(feat.double(),ref,atol=3e-6,rtol=1e-6)
print('maximum feature error',float((feat-ref).abs().max()))
args=dict(gradient=x,history=h,pinned=pin,graph=g)
with torch.no_grad():
    dx,init=model(**args)
    assert not dx.count_nonzero()
    torch.testing.assert_close(init.log_scale,h.log_scale,atol=2e-6,rtol=0)
    # Exercise both paths using nonzero output weights only in the check process.
    for head in (model.scale_head,model.direction_head):
        head[-1].weight.normal_(std=.025)
    model.local_qk.weight[16:].normal_(std=.05)
    model.scale_qk.weight[8:].normal_(std=.13)
out=model(**args)[0]
out.backward(torch.randn_like(out))
assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
stats=model.attention_stats(True)
assert min(stats[k] for k in ('global_input_grad','local_input_grad','history_dx_grad'))>0
print('gradient check',stats)
with torch.no_grad():
    w=model.input_encoder[0].weight
    for c in (slice(0,6),slice(6,12)):
        keep=w[:,c].clone()
        w[:,c].zero_()
        change=(model(**args)[0]-out).norm()
        w[:,c].copy_(keep)
        assert change>0
        print('ablate',c,'change',change.item())
    x[1:5].normal_()
    torch.testing.assert_close(model(**args)[0][5:],out[5:],rtol=1e-5,atol=1e-10)


import torch.nn.functional as F
def diff(v,r):return float((v.detach().double()-r.detach()).norm()/r.detach().norm().clamp_min(1e-12))
new=model
z=torch.randn(b,n,96,device='cuda',requires_grad=True)
def verify(new,z,dy,limit):
    u=new.vertex_control(z)
    q,k=F.softplus(F.linear(z.double(),new.scale_qk.weight.double())).chunk(2,-1)
    v=z.double()
    for layer in new.scale_head:
        if isinstance(layer,torch.nn.Linear):v=F.linear(v,layer.weight.double(),layer.bias.double())
        else:v=layer(v)
    matrix=q.bmm(k.transpose(1,2))
    ref=2*((matrix/matrix.sum(2,keepdim=True)).bmm(v)*.5).tanh()-1
    targets=[z,new.scale_qk.weight,*new.scale_head.parameters()]
    actual=[u,*torch.autograd.grad(u,targets,dy)]
    expected=[ref,*torch.autograd.grad(ref,targets,dy)]
    errors=[diff(a,c) for a,c in zip(actual,expected)]
    print('scale vs dense fp64 output / hidden / qk / value',errors)
    print('QK max abs',float((actual[2]-expected[2]).abs().max()),'QK max ref',float(expected[2].abs().max()))
    if limit is not None:assert max(errors)<limit
    return actual,expected

from copy import deepcopy
r=torch.randn((b,n,3),device='cuda')
# Verify algebra with the actual log(3) initialization bias in double precision.
verify(deepcopy(model).double(),z.detach().double().requires_grad_(),r.double(),1.e-11)
# Near zero control, also check absolute error for every FP32 tensor.
actual,expected=verify(model,z,r,None)
for v,t in zip(actual,expected):
    torch.testing.assert_close(v.double(),t.double(),rtol=1.e-5,atol=2.e-6)
# Repeat full relative-error test with nontrivial values, avoiding log(3) cancellation.
stress=deepcopy(model)
with torch.no_grad():
    stress.scale_head[-1].weight.mul_(4.)
    stress.scale_head[-1].bias.zero_()
verify(stress,z,r,1.e-5)
with torch.no_grad():
    _,st=model(**args)
    assert st.log_scale.std(1).max()>1e-6
print('PASS')
