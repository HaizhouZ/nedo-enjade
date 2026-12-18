import torch,math
from training.nedo_fb.model import LinearAblation,History
from training.nedo_fb.linear import NeDOFB
from training.nedo_fb.protocol import ARMS,config
from training.nedo_fb.optim import build_optimizers,GraphedOptimizers
from training.nedo_fb.triton_graph import SymmetricTritonGraph

torch.manual_seed(317); B=8;N=971
e=torch.arange(B*N,device='cuda');j=e//N*N+(e+1)%N
graph=SymmetricTritonGraph.build(torch.stack([torch.cat((e,j)),torch.cat((j,e))]),N*B)
g=torch.randn(B,N,3,device='cuda')
mask=torch.arange(N,device='cuda')%107==0
v=torch.randn_like(g)
old=NeDOFB().cuda().train()
with torch.no_grad():
    for l in [old.scale_head[-1],old.direction_head[-1]]:l.weight.normal_(std=.05)
h=History(.3*g,g*.00012,torch.randn(B,1,3,device='cuda')-9.5)
packed=torch.cat([h.last_gradient,h.last_update,h.log_scale.expand_as(g),g[...,:1]*0+1],-1)
ref,_=old(gradient=g,history=h,pinned=mask,graph=graph)
ref_grads=torch.autograd.grad(ref,tuple(old.parameters()),v)
for arm in ARMS:
    cfg=config(arm);net=LinearAblation(cfg).cuda().train();net.load_state_dict(old.state_dict())
    y,_=net(gradient=g,history=packed,pinned=mask,graph=graph,trace=True)
    gs=torch.autograd.grad(y,tuple(net.parameters()),v)
    assert all(t.isfinite().all() for t in gs)
    if arm in ('control','decay','clip'):
        torch.testing.assert_close(y,ref,atol=0,rtol=0)
        for a,b in zip(gs,ref_grads):torch.testing.assert_close(a,b,atol=0,rtol=0)
    if cfg.head_rms:torch.testing.assert_close(net.response_stats[:2],torch.ones_like(net.response_stats[:2]),atol=.005,rtol=.005)
    if arm=='forget':torch.testing.assert_close(y,ref*torch.exp(.05*(math.log(cfg.initial_scale)-h.log_scale)),atol=1.e-9,rtol=1.e-5)
    opts=build_optimizers(net,cfg)
    assert all(z['weight_decay']==cfg.weight_decay for o in opts.values() for z in o.param_groups)
    wrap=GraphedOptimizers(opts,net,g.device,B)
    z=[t.detach().clone() for t in gs]
    wrap.mean_and_clip(z,B)
    full=torch.stack(torch._foreach_norm(gs)).norm()/B
    target=full.clamp_max(1.) if cfg.clip_norm else full
    torch.testing.assert_close(torch.stack(torch._foreach_norm(z)).norm(),target)
    print('PASS',arm,sum(p.numel() for p in net.parameters()),'preclip',float(full),'post',float(target))
