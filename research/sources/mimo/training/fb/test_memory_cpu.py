from training.fb.m3 import *
from nedo.nn.network import LearnedOptimizer,MeshGraph
import copy
torch.manual_seed(42)
c=M3()
a,b=torch.randn(2,8,96)
w=Window(8,'cpu')
_,out=recurrent(c,a,w.args())
w.advance(out,torch.tensor([True,True]),4)
pred,_=recurrent(c,b,w.args())
_,h=c(a,empty(8,'cpu'))
truth,_=c(b,h)
torch.testing.assert_close(pred,truth)
p=list(c.parameters())
ga=torch.autograd.grad(pred.square().sum(),p)
gb=torch.autograd.grad(truth.square().sum(),p)
for x,y in zip(ga,gb):torch.testing.assert_close(x,y)
print('matched explicit two-step cell VJP',max(float((x-y).abs().max()) for x,y in zip(ga,gb)))
w.boundary([True,True],[True,False],4)
assert not w.valid.any() and w.h[1][:4].abs().sum()>0 and not w.h[1][4:].any() and not w.h[2].any()
pred,_=recurrent(c,b,w.args());truth,_=c(b,w.h)
for x,y in zip(torch.autograd.grad(pred.sum(),p),torch.autograd.grad(truth.sum(),p)):torch.testing.assert_close(x,y)
print('boundary detach, slot replacement, no stale K/V passed')
# Compare the batched rank update against separate vertices and an einsum reference.
h=tuple(torch.randn_like(t) for t in empty(8,'cpu'))
z,s=c(a,h)
for i in range(8):
 yi,si=c(a[i:i+1],tuple(v[i:i+1] for v in h))
 torch.testing.assert_close(yi,z[i:i+1])
 for j in range(4):torch.testing.assert_close(si[j],s[j][i:i+1])
print('isolated eight streams passed')
x,z,v=[torch.randn(8,3,32) for i in range(3)]
b,k,q=[torch.randn(8,3,4,4) for i in range(3)]
dt,trap,alpha=torch.rand(3,8,3)
prev=h[1]
y,s=c.update(x,z,b,q,dt,alpha,trap,prev,k,v)
ref=prev*alpha[...,None,None]+torch.einsum('bhp,hrp,bhrs,bh->bhps',x,c.mimo_x,b,dt*trap)+torch.einsum('bhp,hrp,bhrs,bh->bhps',v,c.mimo_x,k,dt*(1-trap)*alpha)
yo=torch.einsum('bhps,bhrs->bhrp',ref,q)+torch.einsum('bhp,hrp,h->bhrp',x,c.mimo_x,c.D)
yo=torch.einsum('bhrp,hrp->bhp',yo*torch.nn.functional.silu(z[:,:,None]*c.mimo_z),c.mimo_o)
torch.testing.assert_close(s,ref)
torch.testing.assert_close(y,yo)
print('MIMO rank-4 match',float((yo-y).abs().max().detach()))
