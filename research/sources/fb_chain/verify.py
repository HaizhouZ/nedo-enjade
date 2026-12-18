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
H=torch.stack(proj(D),1)
normal=torch.tensor([0.,0.,1.]).expand(N,-1)
state=zeros(N,8);state[:,:3]=gpu32(world(H));state[:,4:7]=gpu32(normal);state[:,7]=1
X=gpu32(world(P));delta=gpu32(world(D))
out=zeros(N,3);metrics=zeros(4)
I=ints(torch.zeros(128));I[Field.vertex_count]=N
I.view(torch.float32)[Field.fb_inverse]=.01
I.view(torch.float32)[Field.mesh_width]=.0001
I.view(torch.float32)[Field.plane_width]=.0001
C=gpu32(c);T=gpu32(torch.stack([cx,cy],1))
keys=ints(torch.arange(2*N));rows=ints(torch.arange(N))
data=zeros(16,N);data[12]=.6
old=zeros(N,20);old[:,0]=rows.view(torch.float32);old[:,4]=1
old[:,8:11]=gpu32(world(F));old[:,11]=gpu32(K[:,2]);old[:,14]=gpu32(K[:,1]);old[:,16]=gpu32(K[:,0])
inp=old.clone();post=gpu32(world(torch.stack(val[1:4],1)));inp[:,8:11]=post
mesh[(32,)](X,delta,I,ints(torch.tensor([0,N])),rows,keys,state,data,C,T,inp,old,keys,gpu32(normal),out,metrics,N,N,Field.fb_inverse,Field.mesh_width)
def check(label):
    err=(out-post).cpu().double()-world(grad)
    rel=float(err.norm()/grad.norm())
    print(label,'VJP max',float(err.abs().max()),'rms relative',rel,'work',float(metrics[0]),float(val[0].detach().sum()))
    assert rel<.001 and abs(float(metrics[0])-float(val[0].detach().sum()))<1e-6
check('mesh')
table=zeros(22);table[2]=1;table[8]=.6
S=zeros(4*N);I[Field.collision_thickness]=3*N
active=ints(torch.ones(N));oh=state.clone();oh[:,:3]=gpu32(world(torch.stack([L,u,v],1)))
out.zero_();metrics.zero_()
planes[(N//128,1)](X,delta,I,S,table,active,state,C,T,active,oh,C,T,out,metrics,N,8,Field.fb_inverse,Field.plane_width,Field.collision_thickness,Field.old_q,Field.pair_table)
check('plane')
