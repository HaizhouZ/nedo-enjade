import fb
import torch
from triton_graph import SymmetricTritonGraph
from learned_rms import LearnedOptimizer, mixed_rms
from nedo.nn.network import feature_channels
from nedo.train import runner
from pathlib import Path
import os

torch.manual_seed(317)
net=LearnedOptimizer().cuda()
old=Path('../nedo-fb-physical-time-500k/run')
def load(name):
    return torch.load(old/name,map_location='cuda',weights_only=True)['network']
base=load('initial.pt')
assert all(torch.equal(x,net.state_dict()[k]) for k,x in base.items())
cfg=fb.load_train_config(Path(os.environ['O'])/'train.yaml')
opt=runner.build_optimizers(net,cfg.train)
assert any(p is net.local_logit for p in opt['adamw'].param_groups[0]['params'])
net.load_state_dict(dict(load('weights_500000.pt'),local_logit=net.local_logit.detach()))
B,N=8,53
raw=torch.randn(B,N,3,device='cuda')
raw[0]=0
raw[1]*=1.e24
raw[2]*=1.e-15
raw[3:,0]*=100
idx=torch.arange(B*N,device='cuda').reshape(B,N)
edge=torch.stack([idx.flatten(),idx.roll(1,1).flatten()])
graph=SymmetricTritonGraph.build(torch.cat([edge,edge.flip(0)],1),B*N)
mask=torch.zeros(N,device='cuda',dtype=torch.bool)
z=net.local_logit
h=net.initial_history(raw)
h.last_gradient.copy_(.3*raw)
def feat(v):
    return feature_channels(raw,h,mask[None,:,None],mixed_rms(raw,mask,graph,v),h.log_scale.exp())
q=raw.double().square().mean(-1,keepdim=True)
L=(q+q.roll(1,1)+q.roll(-1,1))/3.
G=q.mean(1,keepdim=True)
w=z.detach().double().requires_grad_()
ref=((1-w.sigmoid())*G[1:]+w.sigmoid()*L[1:]).sqrt()
r=mixed_rms(raw,mask,graph,z)
torch.testing.assert_close(r[1:].double(),ref,rtol=1e-6,atol=0.)
v=torch.randn_like(r[1:])
gd=torch.autograd.grad((ref.log()*v).sum(),w)[0]
g=torch.autograd.grad((r[1:].log()*v).sum(),z)[0]
torch.testing.assert_close(g.double(),gd,rtol=1e-5,atol=1e-6)
print('reference grad',gd.item(),g.item())
# Actual dual-head VJP with per-sample backward normalization.
u,_=net(gradient=raw,history=h,pinned=mask,graph=graph)
u.backward(torch.randn_like(u))
assert torch.isfinite(u).all() and torch.isfinite(z.grad).all() and z.grad.abs().item()>0
print('head grad',z.grad.item())
opt['adamw'].step()
assert z.item()!=0
print('initial matching, AdamW weight',z.sigmoid().item())
