import fb
from chain import *
from potential import work,response
import numpy as np
torch.manual_seed(317)
torch.set_num_threads(1)
N=2048
torch.set_default_dtype(torch.float64)
def rand(a,b):return torch.rand(N)*(b-a)+a
c=rand(.001,.02);cx=rand(.001,.02);cy=rand(.001,.02)
q=rand(.01,.01);w=rand(.0001,.0001);mu=rand(.6,.6);eta=rand(0.,0.)
z=rand(-.0004,.0003);x=rand(-.0002,.0002);y=rand(-.0002,.0002)
L=rand(.1,3.);u=rand(-.5,.5)*L;v=rand(-.2,.2)*L
P=torch.stack([z,x,y],1)
D=torch.randn_like(P)*.000045
Y=torch.zeros_like(z)
a=response(z,x,y,L,u,v,c,cx,cy,q,w,mu,eta,z)
F=torch.stack(a[:3],1);K=torch.stack(a[3:6],1)
def proj(D):
    s=F-K*D
    h=s[:,0].clamp_min(0)
    t=s[:,1:]; t=t*torch.minimum(torch.ones_like(h),mu*h/t.norm(dim=1).clamp_min(1e-20))[:,None]
    return h,t[:,0],t[:,1]
def loss(D):
    return work(*D.T,*proj(D),z,x,y,c,cx,cy,q,w,mu,eta,z)[1]
D.requires_grad_()
val=loss(D)
grad=torch.autograd.grad(val[0].sum(),D)[0]
D=D.detach()
eps=1e-10
fd=torch.stack([(loss(D+eps*e)[0]-loss(D-eps*e)[0])/(2*eps) for e in torch.eye(3)],1)
print('FP64 max FD error',float((fd-grad).abs().max()),'rms relative',float((fd-grad).norm()/grad.norm()))
assert (fd-grad).norm()/grad.norm()<1e-6
def world(r):return torch.stack([-r[:,2],r[:,1],r[:,0]],1)
def gpu32(x):return x.detach().to('cuda',torch.float32).contiguous()
def ints(x):return x.to('cuda',torch.int32).contiguous()
def zeros(*s):return torch.zeros(*s,device='cuda',dtype=torch.float32)
