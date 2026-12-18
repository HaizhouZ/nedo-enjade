"""Verify trainable model VJPs on two batches with nonzero head activations."""
import math,hashlib,json,torch,os
from pathlib import Path
from training.nedo_fb.model import LinearAblation
from training.nedo_fb.protocol import config
from training.nedo_fb.triton_graph import SymmetricTritonGraph
def fingerprint(m):
    return hashlib.sha256(b''.join(t.detach().cpu().numpy().tobytes() for t in m.state_dict().values())).hexdigest()
arms={'half':(1,1),'A':(0,1),'B':(1,0),'C':(0,0)}
keep=lambda c:{k:v for k,v in c.items() if k not in ('arm','direction_reg_rms','delta_reg_l2','backward','normalization')}
dev='cuda'
print(torch.__version__,torch.cuda.get_device_name(0))
torch.manual_seed(317)
h=LinearAblation(config('half')).to(dev)
print('initial',fingerprint(h))
assert sum(x.numel() for x in h.parameters())==113574
baseline=config('half').metadata()
if Path('half_protocol.json').exists():assert json.loads(Path('half_protocol.json').read_text())==baseline
with torch.no_grad():
    for head in (h.scale_head,h.direction_head):
        head[-1].weight.normal_(std=.025)
        head[-1].bias.normal_(std=.08)
for n in (1089,23059):
    i=torch.arange(n*8,device=dev)
    j=i//n*n+(i+1)%n
    graph=SymmetricTritonGraph.build(torch.stack([torch.cat([i,j]),torch.cat([j,i])]),8*n)
    g=torch.randn(8,n,3,device=dev)
    past=h.initial_history(g)
    past[1:,:,:3].normal_();past[1:,:,3:6].normal_(std=.00008);past[1:,:,6:9]=math.log(.0002);past[1:,:,9]=1.
    pin=torch.zeros(n,device=dev,dtype=torch.bool)
    seed=torch.randn_like(g);seed[0]=0
    grads={}
    for arm,(ru,rz) in arms.items():
        c=config(arm);meta=c.metadata()
        assert keep(meta)==keep(baseline)
        assert meta['direction_reg_rms']==(.2 if ru else None) and meta['delta_reg_l2']==(1.25 if rz else None)
        m=LinearAblation(c).to(dev)
        m.load_state_dict(h.state_dict())
        val={}
        def tap(k):
            def store(module,args,v):v.retain_grad();val[k]=v
            return store
        m.direction_head[-1].register_forward_hook(tap('u'))
        m.scale_head[-1].register_forward_hook(tap('z'))
        d,_=m(gradient=g,history=past,pinned=pin,graph=graph,trace=True)
        if arm=='half':d0=d.detach().clone()
        assert torch.equal(d,d0)
        torch.autograd.backward(d,seed)
        grads[arm]=torch.cat([v.grad.flatten() for v in m.parameters()])
        for key,coeff,t in [('u',ru/(.2*math.sqrt(3*n)),seed*m.next_scale.exp()),('z',rz/1.25,(seed*d.detach()).sum(1,True))]:
            v=val[key]
            den=t.norm(dim=(1,2),keepdim=True)
            target=torch.where(den>0,t/den.clamp_min(1e-28)+coeff*v.detach(),0.)
            torch.testing.assert_close(v.grad,target,atol=2e-6,rtol=3e-5)
            assert not v.grad[0].any()
        del m
    residual=(grads['half']+grads['C']-grads['A']-grads['B']).norm()/grads['half'].norm()
    assert float(residual)<1e-5
    print('PASS n',n,'factorial gradient residual',float(residual))
