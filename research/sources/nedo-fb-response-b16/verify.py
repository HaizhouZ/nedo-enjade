import torch,math
from training.nedo_fb.model import DualHead,LearnedOptimizer,tangent_activation,normalized_features,free_rms,JOIN
from training.nedo_fb.optim import build_optimizers
from training.nedo_fb.protocol import CONFIG
from training.nedo_fb.triton_graph import SymmetricTritonGraph
torch.manual_seed(317)
B,N=16,4097
t=torch.arange(N*B,device='cuda');j=t//N*N+(t+1)%N
graph=SymmetricTritonGraph.build(torch.stack([torch.cat([t,j]),torch.cat([j,t])]),B*N)
p=torch.arange(N,device='cuda')%103==0
ck=torch.load('../nedo-fb-natural-schur-soc-500k/run/weights_500000.pt',map_location='cpu',weights_only=True)
net=DualHead().cuda().train()
baseline=LearnedOptimizer().cuda().train()
for model in (net,baseline):model.load_state_dict(ck['network'],strict=True)
params=tuple(net.parameters());ps=tuple(baseline.parameters())
opts=build_optimizers(net,CONFIG)
assert [len(opts[s].param_groups[0]['params']) for s in ('adamw','muon')]==[17,7]
z=torch.linspace(-100,100,10001,device='cuda',dtype=torch.float64,requires_grad=True)
u=tangent_activation(z)
torch.testing.assert_close(torch.autograd.grad(u.sum(),z)[0],(1.-z.tanh().square()).clamp_min(.03))
assert torch.equal(u[z.abs()<JOIN],z[z.abs()<JOIN].tanh())
for seed in (0,1):
    g=torch.randn(B,N,3,device='cuda')*torch.logspace(-5,3,B,device='cuda')[:,None,None]
    g[0].zero_()
    g[1:,5,2]*=500
    h=net.initial_history(g)
    h[1::2,:,:3]=g[1::2]*.7
    h[1::2,:,3:6]=torch.randn_like(g[1::2])*.00005
    h[1::2,:,6:9]=-9.
    h[1::2,:,9]=1.
    grad=torch.randn_like(g)
    d=net(gradient=g,history=h,pinned=p,graph=graph)
    calc=torch.autograd.grad(d,params,grad)
    mask=p[None,:,None];v=g.masked_fill(mask,0.)
    old=h[...,:3].masked_fill(mask,0.)
    s=torch.where(h[:,:1,9:]>0,h[:,:1,6:9],math.log(2.5e-5))
    r2=free_rms(v,p).square()
    base=torch.minimum(r2,torch.maximum((r2-v.abs().amax((1,2),keepdim=True).square()/((~mask).sum()*3))/.75,r2/16)).sqrt()
    local=(.5*(v.square().sum(-1,keepdim=True)+old.square().sum(-1,keepdim=True))).sqrt()
    r=torch.maximum(base,.5*(base+local/6.)).clamp_min(torch.finfo(g.dtype).tiny)
    x=10*torch.tanh(torch.cat((v/r,old/r,h[...,3:6].masked_fill(mask,0.)/s.exp()),-1)/10)
    x=baseline.input_encoder(x.flatten(0,1))
    for block in baseline.blocks:x=block(x,graph)
    x=baseline.output_norm(x).view(B,N,-1)
    logits=baseline.direction_head(x)
    direction=logits.clamp(-JOIN,JOIN).tanh()+.03*(logits-logits.clamp(-JOIN,JOIN))
    raw=baseline.scale_head(x.mean(1,keepdim=True))
    ctrl=2*torch.tanh(torch.where(h[:,:1,9:]<1,(raw-math.log(3))/3+math.log(3),raw)/2)-1
    scale=(s+ctrl).clamp_min(-20).exp()
    torch.testing.assert_close(direction*scale,d,rtol=1e-5,atol=1e-9)
    normalized=lambda a:a/a.flatten(1).norm(dim=1).clamp_min(1e-30)[:,None,None]
    gd=torch.autograd.grad(direction,ps,normalized(scale*grad),allow_unused=True,retain_graph=True)
    gs=torch.autograd.grad(ctrl,ps,normalized((d*grad).sum(1,keepdim=True)),allow_unused=True)
    errs=[]
    for (name,w),a,b,c in zip(net.named_parameters(),gd,gs,calc):
        y=(a if a is not None else 0)+(b*(1. if name.startswith('scale_head.') else .5) if b is not None else 0)
        errs.append(float((y-c).norm()/(1.e-10+y.norm())))
        torch.testing.assert_close(y,c,atol=1.e-4,rtol=1.e-4)
    print('batch',B,'max relative parameter gradient error',max(errs),'tensors',len(errs))
    assert max(errs)<1.e-4
print('PASS')
