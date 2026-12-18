from training.nedo_fb.model import DualHead, LearnedOptimizer, History
from training.nedo_fb.triton_graph import SymmetricTritonGraph
import torch,math
B,N=16,421
torch.manual_seed(317)
ck=torch.load('../nedo-fb-natural-schur-soc-500k/run/weights_500000.pt',map_location='cpu',weights_only=True)
i=torch.arange(B*N,device='cuda')
j=(i//N)*N+((i+1)%N)
graph=SymmetricTritonGraph.build(torch.stack((torch.cat((i,j)),torch.cat((j,i)))),B*N)
old=LearnedOptimizer().cuda()
old.load_state_dict(ck['network'])
new=DualHead(True).cuda()
new.import_reference(ck['network'])
pin=torch.arange(N,device='cuda')%31==0
for cold in (True,False):
    g=torch.randn(B,N,3,device='cuda')*torch.logspace(-5,4,B,device='cuda').reshape(B,1,1)
    h=new.initial_history(g)
    if not cold:
        h[...,:3]=torch.randn_like(g)*.4
        h[...,3:6]=torch.randn_like(g)*.00001
        h[...,6:9]=-10.
        h[...,9]=1.
    hist=History(h[...,:3],h[...,3:6],h[:,:1,6:9]) if not cold else old.initial_history(g)
    kwargs=dict(gradient=g,pinned=pin,graph=graph)
    a,ha=old(history=hist,**kwargs)
    b=new(history=h,**kwargs)
    print('cold',cold,'max delta m',float((a.detach()-b.detach()).abs().max()),'scale',float((ha.log_scale.detach()-new.next_scale).abs().max()))
    torch.testing.assert_close(a,b,atol=2e-9,rtol=1e-5)
    seed=torch.randn_like(g)
    ga=torch.autograd.grad(a,tuple(old.parameters()),seed)
    gb=torch.autograd.grad(b,tuple(new.parameters()),seed)
    assert gb[0][:,9].norm()>0
    err=max(float((x-y).norm()/(1.e-20+x.norm())) for x,y in zip(ga,(gb[0][:,:9],*gb[1:])))
    print('max existing parameter VJP relative error',err,'new column gradient',float(gb[0][:,9].norm()))
    assert err<1e-4
    with torch.no_grad():
        new.input_encoder[0].weight[:,9].fill_(.01)
        new.input_encoder[0].weight[::2,9].neg_()
        d=new(history=h,**kwargs)
        u=new(history=h,**{**kwargs,'gradient':g*2})
        if cold:assert (u-d).norm()>0
        new.input_encoder[0].weight[:,9].zero_()
print('PASS')
from training.nedo_fb import optim
from training.nedo_fb.protocol import CONFIG
op=optim.build_optimizers(new,CONFIG)
counts={k:len(o.param_groups[0]['params']) for k,o in op.items()}
print(counts)
assert counts==dict(adamw=17,muon=7)
assert all(any(p is q for q in op['adamw'].param_groups[0]['params']) for head in [new.direction_head,new.scale_head] for p in head[-1].parameters())
