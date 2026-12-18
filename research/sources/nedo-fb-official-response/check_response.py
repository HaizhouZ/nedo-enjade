"""Against upstream LearnedOptimizer, check history, gradients and isolation in mixed batches."""
import torch, math
from nedo.nn import network as nn
from nedo.state import History
from response import response,inputs
torch.set_num_threads(1)
torch.manual_seed(230)
ref=torch.load('../weights_500000.pt',weights_only=True,map_location='cpu')['network']
net=nn.LearnedOptimizer().double()
net.load_state_dict(ref)
orig=net.forward
orig_scale=net.initial_scale
n=47
e=torch.arange(n)
e=torch.stack((e,(e+1)%n))
e=torch.cat([e,e.flip(0)],1)
p=e.new_zeros(n,dtype=torch.bool)
p[0]=True
def graph(b):
    return nn.MeshGraph.build(torch.cat([e+n*j for j in range(b)],1),b*n)
g=torch.randn(3,n,3,dtype=torch.float64)
g[2,2,0]=600
h=net.initial_history(g)
h.last_gradient[1:]=torch.randn_like(g[1:])
h.last_update[1:]=torch.randn_like(g[1:])*1.e-4
seed=torch.randn_like(g)
def run(a,h,v):
    u,now=net(gradient=a,history=h,pinned=p,graph=graph(a.size(0)))
    assert torch.equal(now.last_gradient,a.masked_fill(p[None,:,None],0))
    grads=torch.autograd.grad(u,list(net.parameters()),v)
    assert all(torch.isfinite(t).all() for t in (*grads,u,now.log_scale))
    return u,grads
# In the no-calibration limit, use states where no force dominates the RMS.
a=run(g[:2],History(h.last_gradient[:2],h.last_update[:2],h.log_scale[:2]),seed[:2])
with response(net,k=1.e10,direction_temperature=1.,scale_temperature=1.,initial_multiplier=1.):
    b=run(g[:2],History(h.last_gradient[:2],h.last_update[:2],h.log_scale[:2]),seed[:2])
    for x,y in zip([a[0],*a[1]],[b[0],*b[1]]):
        torch.testing.assert_close(x,y,atol=1.e-11,rtol=1.e-11)
print('uncalibrated reference output and all parameter VJPs match')
for kind in ('tanh','leaky','algebraic'):
    with response(net,activation=kind):
        assert net.initial_scale==orig_scale/4
        y,grads=run(g,h,seed)
        serial=[]
        for i in range(3):
            ys,gs=run(g[i:i+1],History(h.last_gradient[i:i+1],h.last_update[i:i+1],h.log_scale[i:i+1]),seed[i:i+1])
            torch.testing.assert_close(ys,y[i:i+1],atol=1.e-12,rtol=1.e-12)
            serial.append(gs)
        for j,w in enumerate(grads):
            torch.testing.assert_close(w,sum(v[j] for v in serial),atol=1.e-10,rtol=1.e-10)
        z=g*0
        run(z,net.initial_history(z),seed)
        # Uniform scaling remains invisible on the first step.
        ya,_=run(g,net.initial_history(g),seed)
        yb,_=run(2*g,net.initial_history(g),seed)
        torch.testing.assert_close(ya,yb)
        x=g.masked_fill(p[None,:,None],0.)
        f=inputs(x,h,p[None,:,None],nn.free_rms(x,p),h.log_scale.exp(),6.)
        assert not f[:,0].any()
        assert (f[...,:6].abs()<=10*math.tanh(6*math.sqrt(2)/10)+1.e-10).all()
    assert net.forward==orig and net.initial_scale==orig_scale
    assert all(torch.equal(t,ref[k].double()) for k,t in net.state_dict().items())
    print(kind,'mixed history, zero force, pinned vertices, serialization, restoration OK')

from response import legacy_response
with legacy_response(net):
    x,params=run(g,h,seed)
with response(net,activation='leaky',direction_temperature=1.):
    y,params2=run(g,h,seed)
for x1,x2 in zip((x,*params),(y,*params2)):
    torch.testing.assert_close(x1,x2,rtol=0.,atol=0.)
print('leaky6 preset and tested constants match exactly')
