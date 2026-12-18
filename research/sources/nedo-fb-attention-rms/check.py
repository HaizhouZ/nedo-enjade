import fb,torch,os
from triton_graph import SymmetricTritonGraph
from learned_rms import LearnedOptimizer,RING,RANK,free_rms,feature_channels
from nedo.train import runner
from pathlib import Path
torch.manual_seed(317)
net=LearnedOptimizer().cuda()
base=torch.load("baseline_initial.pt",map_location="cuda",weights_only=True)['network']
assert all(torch.equal(x,net.state_dict()[k]) for k,x in base.items())
B,N=8,53
raw=torch.randn(B,N,3,device='cuda')
raw[0]=0
raw[1]*=1.e24
raw[2]*=1.e-15
raw[3:,0]*=100
idx=torch.arange(B*N,device='cuda').reshape(B,N)
edge=torch.stack([idx.flatten(),idx.roll(1,1).flatten()])
graph=SymmetricTritonGraph.build(torch.cat([edge,edge.flip(0)],1),B*N)
pin=torch.zeros(N,device='cuda',dtype=torch.bool)
mask=pin[None,:,None]
h=net.initial_history(raw)
h.last_gradient.copy_(.3*raw)
scale=h.log_scale.exp()
m=net.normalizer
def test_rms(a):return m(a,h,mask,pin,graph,scale)
G=free_rms(raw,pin)
ring=lambda q:(q+q.roll(1,1)+q.roll(-1,1))/3.
values=raw.double().square().mean(2,keepdim=True)
mean=values.mean(1,keepdim=True)
init=((mean+ring(values))/2 if RING else mean.expand_as(values)).sqrt()
r=test_rms(raw)
err=(r[1:]/init[1:]-1).abs().max().item()
assert torch.isfinite(r).all() and err<2e-6
print('initial RMS max rel',err)
# Uniform keys at initialization. Query gradients start after the first key update.
r[1:].log().mean().backward()
assert m.qk.weight.grad[RANK:].norm()>0
net.zero_grad(set_to_none=True)
with torch.no_grad():
 m.qk.weight[RANK:].normal_(std=.2)
 if RING:m.local.weight.normal_(std=.2)
r=test_rms(raw)
f=feature_channels(raw,h,mask,G,scale)
q,k=torch.nn.functional.softplus(m.qk(f).double()).chunk(2,dim=-1)
A=q@k.transpose(1,2)
dense=(A@values)/A.sum(-1,keepdim=True)
if RING:
 gate=m.local(f).double().sigmoid()
 dense=dense*(1-gate)+ring(values)*gate
dense=dense[1:].sqrt()
v=torch.randn_like(r[1:])
params=tuple(m.parameters())
a=torch.autograd.grad((r[1:].log()*v).sum(),params)
b=torch.autograd.grad((dense.log()*v).sum(),params)
diff=max(float((i-j).norm()/j.norm()) for i,j in zip(a,b))
print('dense reference max rel',float((r[1:]/dense-1).abs().max()),'VJP rel',diff)
assert diff<2e-5
torch.testing.assert_close(r[1:].double(),dense,rtol=2e-6,atol=0)
u=raw.clone();u[-1]=0
assert torch.equal(test_rms(u)[:-1],r[:-1])
with torch.no_grad():net.direction_head[-1].weight.normal_(std=.01)
dx,_=net(gradient=raw,history=h,pinned=pin,graph=graph)
dx.backward(torch.randn_like(dx))
assert torch.isfinite(dx).all() and all(torch.isfinite(p.grad).all() for p in params)
print('dual-head VJP',net.attention_stats(True))
