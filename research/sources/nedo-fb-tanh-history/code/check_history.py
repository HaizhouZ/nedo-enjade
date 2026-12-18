from dataclasses import asdict
from pathlib import Path
import os,torch,fb
from history_only import HistoryOnly,MODEL,load_policy
from triton_graph import SymmetricTritonGraph
from training.triton_layer_norm import fuse_layer_norms

cfg=fb.load_train_config(Path(os.environ['O'])/'train.yaml')
torch.manual_seed(cfg.seed)
net=HistoryOnly(**asdict(cfg.network)).cuda()
base=torch.load('../nedo-fb-physical-time-500k/run/initial.pt',map_location='cpu',weights_only=True)['network']
assert all(torch.equal(x.cpu(),base[k]) for k,x in net.state_dict().items())
print('initial weights identical',len(base))
fuse_layer_norms(net)
B,N=8,31
g=torch.randn(B,N,3,device='cuda')
mask=torch.zeros(N,dtype=torch.bool,device='cuda')
idx=torch.arange(N,device='cuda')
e=torch.stack((idx,idx.roll(1)))
e=torch.cat((e,e.flip(0)),1)
graph=SymmetricTritonGraph.build(torch.cat([e+i*N for i in range(B)],1),N*B)
h=net.initial_history(g)
args=dict(gradient=g,history=h,pinned=mask,graph=graph)
direction=net.direction_head[-1]
def check():
    with torch.no_grad():direction.bias.copy_(g.new_tensor([.5,-3.,100.]))
    dx,fut=net(**args)
    torch.testing.assert_close(fut.log_scale,h.log_scale)
    torch.testing.assert_close(dx/h.log_scale.exp(),direction.bias.expand_as(dx))
    torch.testing.assert_close(fut.last_update,direction.bias.tanh().expand_as(dx))
    assert not fut.last_update.requires_grad
    # Direction VJP must survive at 100 despite saturating the history.
    seed=torch.zeros_like(dx);seed[:,:,2]=1
    grads,=torch.autograd.grad(dx,direction.bias,seed)
    torch.testing.assert_close(grads,g.new_tensor([0.,0.,B*N**.5]))
    seen=[]
    hook=net.input_encoder.register_forward_pre_hook(lambda _,x:seen.append(x[0].detach()))
    net(**{**args,'history':fut})
    hook.remove()
    torch.testing.assert_close(seen[0][:,6:],fut.last_update.flatten(0,1))
    print('raw',dx[0,0].tolist(),'history',fut.last_update[0,0].tolist(),'direction VJP',grads.tolist())
check()
with torch.no_grad():
    cg=torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg):
        dx,fut=net(**args)
    for u in (-100.,0.,.25,10.,1000.):
        direction.bias.fill_(u)
        cg.replay()
        torch.testing.assert_close(dx,h.log_scale.exp().expand_as(dx)*u)
        torch.testing.assert_close(fut.last_update,torch.full_like(dx,u).tanh())
    ck=dict(network_variant=MODEL,network_args=asdict(cfg.network),network=net.state_dict())
    restored=load_policy(ck)
    torch.testing.assert_close(restored(**args)[0],dx)
    print('batch 8 CUDA Graph replay, VJP, history input and checkpoint PASS')
