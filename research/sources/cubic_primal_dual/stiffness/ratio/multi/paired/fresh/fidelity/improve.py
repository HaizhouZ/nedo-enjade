from formula import *
class Multi(Rational):
 def __init__(self,n):
  super().__init__(n)
  self.u=nn.Parameter(t.randn(30,3*n)*.09)
  self.proj0=nn.Parameter(t.randn(n,3*n)*(.30/n**.5))
  self.head=nn.Parameter(t.randn(n,3*n)*(.3/n**.5))
  self.v.data*=.3
 def forward(self,obs,graph):
  B,N=obs.shape[:2]
  X=10*t.tanh(obs.reshape(-1,9)*.1)
  x=obs.reshape(-1,3,3)
  xx=x.square().mean(1,keepdim=True)
  v1=x*t.rsqrt(.01+xx)
  v2=x*t.rsqrt(1+xx)
  a=t.cat([X,v1.flatten(1),v2.flatten(1),xx.view(-1,3).add(.01).log()*.2],1)
  x=self.unit(self.proj(t.addmm(self.b,a,self.u)))
  x=self.unit(x+self.proj(x@self.proj0))
  y=self.unit(self.proj(t.addmm(self.d,t.cat([x,graph.neighbor_mean(x)],-1),self.c)))
  a=self.unit(y+self.proj(y@self.r))
  v=t.addmm(self.bias,a+self.proj(a@self.head),self.q).reshape(B,N,3)
  S=a.view(B,N,-1).mean(1)@self.v+self.f
  cold=(obs[...,1].abs().amax((1,2))==0)[:,None]
  gain=t.where(cold,1.,2*t.tanh(.5*S)-1)
  return t.tanh(v),gain[:,None]
if __name__=='__main__':
 s=t.cuda.Stream()
 with t.cuda.stream(s):fit(sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),Multi)
