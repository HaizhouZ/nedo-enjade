from filter import *
class Kernel(nn.Module):
 def __init__(self,n):
  super().__init__()
  self.x=nn.Linear(21,n*2)
  self.u=nn.Linear(n*2,n)
  self.v=nn.Linear(2*n,4*n)
  self.h=nn.Linear(n*4,n)
  self.d=nn.Sequential(nn.Linear(n,n),nn.SiLU(),nn.Linear(n,3))
  self.g=nn.Linear(n,3)
 def forward(self,obs,graph):
  B,N=obs.shape[:2]
  q=obs.reshape(-1,3,3)
  g=q.square().mean(1,keepdim=True)
  X=t.cat([10*t.tanh(.1*q).flatten(1),(q*t.rsqrt(.01+g)).flatten(1),t.log(.01+g).view(-1,3)*.2],1)
  z=self.u(nn.functional.silu(self.x(X)))
  unit=lambda x:nn.functional.layer_norm(x,(x.shape[-1],))
  p=graph.neighbor_mean(unit(z))
  a=t.cat([z,p],1)
  y=unit(self.h(nn.functional.gelu(self.v(a)))+z)
  d=self.d(y).view(B,N,3).tanh()
  S=self.g(y.view(B,N,-1).mean(1))
  cold=(obs[...,1].abs().amax((1,2))==0)[:,None]
  gain=t.where(cold,1.,2*t.tanh(.5*S)-1)
  return d,gain[:,None]
if __name__=='__main__':
 s=t.cuda.Stream()
 with t.cuda.stream(s):fit(sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),Kernel)
