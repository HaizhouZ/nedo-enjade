import fb,torch,os
import reference_rms as ref
from learned_rms import LearnedOptimizer,prepare_edges,LocalAttention
from triton_graph import SymmetricTritonGraph
from training.triton_layer_norm import fuse_layer_norms

seed=int(os.environ['RMS_ARM'][4:])
torch.manual_seed(seed)
b,n=3,43
idx=torch.arange(b*n,device='cuda').view(b,n)
edge=torch.stack([idx.flatten(),idx.roll(1,1).flatten()])
extra=torch.stack([idx[:,0:1].expand(-1,15).flatten(),idx[:,2:17].flatten()])
e=torch.cat((edge,extra),1)
e=torch.cat((e,e.flip(0)),1)
g=SymmetricTritonGraph.build(e,b*n)
prepare_edges(g)
qk=torch.randn(b*n,32,device='cuda',requires_grad=True)
x=torch.randn(b*n,96,device='cuda',requires_grad=True)
out=LocalAttention.apply(qk,x,g)
q,k=qk.double().view(b*n,2,4,4).unbind(1)
mask=torch.zeros(b*n,b*n,dtype=torch.bool,device='cuda')
mask[e[1],e[0]]=True
w=(torch.einsum('ihd,jhd->hij',q,k)*.5).masked_fill(~mask,-torch.inf).softmax(-1)
gold=torch.einsum('hij,jhd->ihd',w,x.double().view(b*n,4,24)).reshape_as(x)
dy=torch.randn_like(out)
def diff(v,r):return float((v.detach().double()-r.detach()).norm()/r.detach().norm().clamp_min(1e-12))
errs=[diff(out,gold)]+[diff(a,c) for a,c in zip(torch.autograd.grad(out,(qk,x),dy),torch.autograd.grad(gold,(qk,x),dy))]
print('Triton fp32 vs dense fp64, output / dQK / dV',errs)
assert max(errs)<2e-6
torch.manual_seed(seed)
import torch.nn.functional as F
new=LearnedOptimizer().cuda()
new.pool=object()
fuse_layer_norms(new)
raw=torch.randn(b,n,3,device='cuda')
h=new.initial_history(raw)
assert h.log_scale.shape==raw.shape and h.log_scale.is_contiguous()
h.last_update.normal_(std=1e-4)
h.last_gradient.normal_()
args=dict(gradient=raw,history=h,pinned=torch.zeros(n,dtype=torch.bool,device='cuda'),graph=g)
with torch.no_grad():
    y,st=new(**args)
    torch.testing.assert_close(st.log_scale,h.log_scale,rtol=0,atol=2e-6)
    assert not y.count_nonzero()
    new.scale_head[-1].weight.normal_(std=.05)
    new.direction_head[-1].weight.normal_(std=.02)
    new.scale_qk.weight[8:].normal_(std=.13)
z=torch.randn(b,n,96,device='cuda',requires_grad=True)
u=new.vertex_control(z)
q,k=F.softplus(F.linear(z.double(),new.scale_qk.weight.double())).chunk(2,-1)
v=z.double()
for layer in new.scale_head:
    if isinstance(layer,torch.nn.Linear):v=F.linear(v,layer.weight.double(),layer.bias.double())
    else:v=layer(v)
matrix=q.bmm(k.transpose(1,2))
ref=2*((matrix/matrix.sum(2,keepdim=True)).bmm(v)*.5).tanh()-1
targets=[z,new.scale_qk.weight,*new.scale_head.parameters()]
r=torch.randn_like(u)
errors=[diff(u,ref)]+[diff(a,c) for a,c in zip(torch.autograd.grad(u,targets,r),torch.autograd.grad(ref,targets,r))]
print('scale vs dense fp64 output / hidden / qk / value',errors)
assert max(errors)<1e-5
y,st=new(**args)
y.backward(torch.randn_like(y))
assert all(p.grad is not None and p.grad.isfinite().all() for p in new.parameters())
assert st.log_scale.std(1).max()>1e-6
with torch.no_grad():
    raw[1:]*=-1
    torch.testing.assert_close(y[0],new(**args)[0][0],rtol=1e-5,atol=1e-9)
print('PASS',new.attention_stats(True))
