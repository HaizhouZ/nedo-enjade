from pathlib import Path
import importlib.util,os
import fb, torch
from learned_rms import LearnedOptimizer,spatial_message
from triton_graph import SymmetricTritonGraph
root=Path('../nedo-fb-global-message')
spec=importlib.util.spec_from_file_location('old_spatial',root/'code/learned_rms.py')
old=importlib.util.module_from_spec(spec)
os.environ['RMS_ARM']='global_message'
spec.loader.exec_module(old)
os.environ['RMS_ARM']='global_broadcast'
torch.manual_seed(317)
def load(p):return torch.load(p,map_location='cuda',weights_only=True)['network']
net=LearnedOptimizer().cuda()
base=load(root/'global_message/run/initial.pt')
assert all(torch.equal(v,net.state_dict()[k]) for k,v in base.items())
ref=old.LearnedOptimizer().cuda()
weights=load(root/'global_message/run/weights_050000.pt')
net.load_state_dict(weights)
ref.load_state_dict(weights)
B,N=8,123
idx=torch.arange(B*N,device='cuda').reshape(B,N)
edge=torch.stack([idx.flatten(),idx.roll(1,1).flatten()])
graph=SymmetricTritonGraph.build(torch.cat([edge,edge.flip(0)],1),B*N)
raw=torch.randn(B,N,3,device='cuda')
raw[:,0,:]*=50
mask=torch.zeros(N,device='cuda',dtype=torch.bool)
hist=net.initial_history(raw)
hist.last_gradient.copy_(.15*raw)
hist.last_update.normal_(0,1.e-5)
def mean_hook(mod,args,y):
 u=y.reshape(B,N,-1)
 return u.mean(1,keepdim=True).expand_as(u).reshape_as(y)
ref.global_out.register_forward_hook(mean_hook)
def run(m,x):return m(gradient=x,history=hist,pinned=mask,graph=graph)[0]
a=run(net,raw)
b=run(ref,raw)
v=torch.randn_like(a)
a.backward(v);b.backward(v)
def err(x,y):return float(((x-y).norm()/y.norm().clamp_min(1e-16)).detach())
def grad(m):return torch.cat([p.grad.flatten() for p in m.parameters()])
print('matching baseline initialization; relative errors for output and parameter VJP',err(a,b),err(grad(net),grad(ref)))
assert err(a,b)<2.e-5 and err(grad(net),grad(ref))<2.e-5
pert=raw.clone();pert[-1].mul_(8)
assert torch.equal(run(net,pert)[:-1],a[:-1])
q,k=[torch.rand(B,N,8,device='cuda',requires_grad=True) for _ in range(2)]
val=torch.randn_like(q,requires_grad=True)
den=q.bmm(k.transpose(1,2).bmm(torch.ones_like(q[:,:,:1])))
fast=spatial_message(q,k,val,den)
A=q.double()@k.double().transpose(1,2)
dense=((A@val.double())/A.sum(2,keepdim=True)).mean(1,keepdim=True)
v=torch.randn_like(fast)
x=torch.autograd.grad((fast*v).sum(),(q,k,val))
y=torch.autograd.grad((dense*v).sum(),(q,k,val))
e=[err(i.double(),j) for i,j in zip((fast,*x),(dense,*y))]
print('batch independence OK; vs dense FP64: forward Q K V',e)
assert max(e)<2e-5
