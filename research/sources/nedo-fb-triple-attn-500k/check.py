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
old=ref.LearnedOptimizer().cuda()
torch.manual_seed(seed)
new=LearnedOptimizer().cuda()
new.pool=object()  # WorldBatch attaches the training pool here.
assert all(torch.equal(v,new.state_dict()[k]) for k,v in old.state_dict().items())
for model in (old,new):fuse_layer_norms(model)
with torch.no_grad():
    for name in ('scale_head','direction_head'):
        w=getattr(old,name)[-1].weight
        w.normal_(std=.025)
        getattr(new,name)[-1].weight.copy_(w)
raw=torch.randn(b,n,3,device='cuda')
h=old.initial_history(raw)
h.last_gradient.normal_()
h.last_update.normal_(std=1e-4)
args=dict(gradient=raw,history=h,pinned=torch.zeros(n,dtype=torch.bool,device='cuda'),graph=g)
dx,state=old(**args)
y,st=new(**args)
r=torch.randn_like(dx)
dx.backward(r)
y.backward(r)
grad=dict(new.named_parameters())
def flat(params):return torch.cat([p.grad.flatten() for p in params])
err=[diff(y,dx),diff(st.log_scale,state.log_scale),diff(flat([grad[k] for k,_ in old.named_parameters()]),flat(old.parameters()))]
print('uniform attention vs nontrivial baseline, dx / log_scale / shared gradients',err)
assert max(err)<2e-5
assert new.local_qk.weight.grad[16:].norm()>0 and new.pool_query.grad.norm()>0
with torch.no_grad():
    new.normalizer.qk.weight[8:].normal_(std=.15)
    new.local_qk.weight[16:].normal_(std=.1)
    new.pool_query.normal_()
new.zero_grad(set_to_none=True)
out=new(**args)[0]
out.backward(r)
assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in new.parameters())
raw[1:]*=20
with torch.no_grad():torch.testing.assert_close(out[0],new(**args)[0][0],rtol=1e-5,atol=1e-10)
print('PASS batch isolation, gradients',new.attention_stats(True))
