import torch,math
from training.nedo_fb.scale_memory import NativeDual,History,LearnedOptimizer,ScaleMemory
from training.nedo_fb.protocol import config
from training.nedo_fb.triton_graph import SymmetricTritonGraph
torch.manual_seed(317)
B,N=8,1089
i=torch.arange(B*N,device='cuda')
j=i//N*N+(i+1)%N
graph=SymmetricTritonGraph.build(torch.stack([torch.cat([i,j]),torch.cat([j,i])]),B*N)
g=torch.randn(B,N,3,device='cuda')
pin=torch.zeros(N,device='cuda',dtype=torch.bool)
v=torch.randn_like(g)
h=History(.4*g,g*1e-4,torch.zeros(B,1,3,device='cuda')-9.)
packed=torch.cat([h.last_gradient,h.last_update,h.log_scale.expand_as(g),g[...,:1]*0+1],-1)
old=LearnedOptimizer().cuda()
with torch.no_grad():
    for layer in [old.direction_head[-1],old.scale_head[-1]]:layer.weight.normal_(std=.1)
ref,_=old(gradient=g,history=h,pinned=pin,graph=graph)
rg=torch.autograd.grad(ref,tuple(old.parameters()),v)
for arm in ['native','delta','edit']:
    net=NativeDual(config(arm)).cuda()
    net.load_state_dict(old.state_dict(),strict=arm=='native')
    mem=net.initial_memory(g)
    kw=dict(gradient=g,history=packed,pinned=pin,graph=graph,memory=mem)
    y,_=net(**kw,trace=True)
    grads=torch.autograd.grad(y,tuple(net.parameters()),v)
    assert all(t.isfinite().all() for t in grads)
    net.eval()
    assert torch.equal(y,net(**kw))
    if arm=='native':
        assert torch.equal(y,ref)
        for a,b in zip(grads,rg):torch.testing.assert_close(a,b,atol=0,rtol=0)
    print(arm,'parameters',sum(p.numel() for p in net.parameters()),'train=eval')
m=ScaleMemory(96).cuda()
token=torch.randn(8,1,96,device='cuda')
S=torch.randn_like(mem)
R=torch.rand(8,1,1,device='cuda')
o,u=m(token,R,S)
q,k,v,b,w,r,t=m.proj(torch.cat([token,torch.log1p(R)],-1)).split([8,8,32,8,32,8,32],-1)
F=torch.nn.functional
k=F.normalize(F.silu(k),dim=-1,eps=1e-6)
D=torch.diag_embed(torch.exp(-m.log_rate.exp()*F.softplus(r+m.dt_bias)).squeeze(1))
expected=(torch.eye(8,device='cuda')-k.transpose(1,2)@(k*b.sigmoid()))@D@S+k.transpose(1,2)@(w.sigmoid()*F.silu(v))
torch.testing.assert_close(u,expected,atol=2e-6,rtol=1e-5)
print('eq10 dense error',float((u-expected).detach().abs().max()))
from training.nedo_fb.scale_memory import edit_log_scale
a,z,r=(torch.randn(8192,device='cuda',requires_grad=True) for _ in range(3))
tau=F.softplus(r)
c=edit_log_scale(a,z,r)
torch.testing.assert_close(c,(a+tau*z)/(1.+tau),rtol=2e-6,atol=5e-7)
assert ((c-a)*(c-z)<=1e-6).all()
ga,gz,gr=torch.autograd.grad(c.sum(),(a,z,r))
torch.testing.assert_close(ga,1./(1.+tau))
torch.testing.assert_close(gz,tau/(1.+tau))
torch.testing.assert_close(gr,r.sigmoid()*(z-a)/(1.+tau).square())
print('edit minimizer and Jacobian verified')
