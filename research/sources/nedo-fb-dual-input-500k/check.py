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
    assert not model(**args)[0].count_nonzero()
    # Exercise both paths using nonzero output weights only in the check process.
    for head in (model.scale_head,model.direction_head):
        head[-1].weight.normal_(std=.025)
    model.local_qk.weight[16:].normal_(std=.05)
    model.pool_query.normal_()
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
print('PASS')
