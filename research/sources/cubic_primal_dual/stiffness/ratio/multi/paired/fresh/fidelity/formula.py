from filter import *
class Rational(nn.Module):
 def __init__(self,n=32):
  super().__init__()
  self.u=nn.Parameter(t.randn(9,3*n)*.18)
  self.b=nn.Parameter(t.randn(3*n)*.08)
  self.c=nn.Parameter(t.randn(2*n,3*n)*(.44/n**.5))
  self.d=nn.Parameter(t.randn(3*n)*.08)
  self.r=nn.Parameter(t.randn(n,3*n)*(.35/n**.5))
  self.q=nn.Parameter(t.randn(n,3)*(.12/n**.5))
  self.v=nn.Parameter(t.randn(n,3)*.23)
  self.f=nn.Parameter(t.zeros(3))
  self.bias=nn.Parameter(t.zeros(3))
 def proj(self,x):
  a,b,c=x.chunk(3,-1)
  return a+b*c
 def unit(self,y):
  return y*t.rsqrt(.025+y.square().mean(-1,keepdim=True))
 def forward(self,obs,graph):
  B,N=obs.shape[:2]
  X=10*t.tanh(obs.reshape(-1,9)*.1)
  x=self.unit(self.proj(t.addmm(self.b,X,self.u)))
  y=self.unit(self.proj(t.addmm(self.d,t.cat([x,graph.neighbor_mean(x)],-1),self.c)))
  a=self.unit(y+self.proj(y@self.r))
  v=t.addmm(self.bias,a,self.q).reshape(B,N,3)
  S=a.view(B,N,-1).mean(1)@self.v+self.f
  cold=(obs[...,1].abs().amax((1,2))==0)[:,None]
  gain=t.where(cold,1.,2*t.tanh(.5*S)-1)
  return t.tanh(v),gain[:,None]
def factory(name,state):
 if 'inp' in state:
  from reduced import Reduced
  return Reduced(state)
 if 'u.weight' in state:
  from kernel import Kernel
  return Kernel(state['u.weight'].shape[0])
 if 'proj0' in state:
  from improve import Multi
  return Multi(state['q'].shape[0])
 return Rational(state['q'].shape[0])
if __name__=='__main__':
 s=t.cuda.Stream()
 with t.cuda.stream(s):fit(sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),Rational)
