import fb
from secant import *
import sys
sys.path.insert(0,'../merit_unit')
from potential import response
torch.set_num_threads(1)
torch.manual_seed(317)
N=1024
dev=sys.argv[1]
def zeros(*s):return torch.zeros(*s,device=dev)
def rand(a,b):return torch.rand(N,device=dev)*(b-a)+a
I=torch.zeros(128,dtype=torch.int32,device=dev)
I.view(torch.float32)[Field.fb_inverse]=.01
I.view(torch.float32)[Field.plane_width]=.0001
I[Field.collision_thickness]=3*N
S=zeros(4*N);table=zeros(22);table[2]=1;table[8]=.6
on=torch.ones(N,dtype=torch.int32,device=dev)
C=rand(.001,.02);T=torch.stack([rand(.001,.02),rand(.001,.02)],1)
X=torch.stack([rand(-.0004,.0004),rand(-.0004,.0004),rand(-.0002,.0001)],1)
def state():
 h=zeros(N,8);h[:,2]=rand(.1,3);h[:,0]=rand(-.3,.3)*h[:,2];h[:,1]=rand(-.3,.3)*h[:,2];return h
old,new=state(),state()
def f(h):
 x,y,z=X.double().T;u,v,L=h[:,:3].double().T
 a,b,c,*_=response(z,y,-x,L,v,-u,C.double(),T[:,0].double(),T[:,1].double(),.01+0.*z,.0001+0.*z,.6+0.*z,0.*z,z)
 return torch.stack([-c,b,a],1)
G=zeros(N,3)
planes[(N//128,1)](X,I,S,table,on,new,on,old,C,T,G,N,8,Field.fb_inverse,Field.plane_width,Field.collision_thickness,Field.old_q,Field.pair_table)
target=f(old)-f(new)
err=(target-G).norm()/target.norm()
print('plane correction relative error',err.item());assert err<.001
from endpoint import endpoint_plane
for post,proj in [(False,False),(False,True),(True,False)]:
 G.zero_()
 endpoint_plane[(N//128,1)](X,torch.zeros_like(X),I,S,table,on,old,C,T,G,post,proj,N,8,Field.fb_inverse,Field.plane_width,Field.collision_thickness,Field.old_q,Field.pair_table)
 target=f(old)
 if proj:
  target[:,:2]*=(.6*old[:,2]/target[:,:2].norm(dim=1).clamp_min(1e-30)).clamp_max(1)[:,None]
  target[:,2].clamp_min_(0)
 if not post:target=-target
 err=(target-G).norm()/target.norm()
 print(post,proj,err.item());assert err<.001
