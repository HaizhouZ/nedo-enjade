import torch,math
from torch import nn
import torch.nn.functional as F
class M3(nn.Module):
    """CPU Mamba-3 SISO. 3 heads of 32, four states, half rotary, one BC group."""
    def __init__(self):
        super().__init__()
        self.h=()
        self.inp=nn.Linear(96,210,bias=False)
        dt=torch.empty(3).uniform_(math.log(.001),math.log(.1)).exp()
        self.dt_bias=nn.Parameter(torch.log(torch.expm1(dt)))
        self.B_bias=nn.Parameter(torch.ones(1,3,4))
        self.C_bias=nn.Parameter(torch.ones(1,3,4))
        self.bn=nn.RMSNorm(4,eps=1e-5);self.cn=nn.RMSNorm(4,eps=1e-5)
        self.D=nn.Parameter(torch.ones(3))
        self.out=nn.Linear(96,96,bias=False)
    def forward(self,u):
        if getattr(self,'frame_features',None) is not None:
            u=u+self.frame_proj(self.frame_features)
        z,x,b,c,dt,a,l,ang=self.inp(u).split([96,96,4,4,3,3,3,1],-1)
        dt=F.softplus(dt+self.dt_bias)
        decay=(a.clamp_min(0)+(1-a.clamp_max(0)).reciprocal()).clamp_min(1e-4)
        alpha=(-dt*decay).exp()
        trap=l.sigmoid()
        phi=ang.tanh()*dt*math.pi
        if self.h:phi=phi+self.h[0]
        co,si=phi.cos(),phi.sin()
        def rot(t):
            p,q,r,s=t.unbind(-1)
            return torch.stack((p*co-q*si,p*si+q*co,r,s),-1)
        B=rot(self.bn(b)[:,None,:]+self.B_bias)
        C=rot(self.cn(c)[:,None,:]+self.C_bias)
        x=x.view(-1,3,32)
        state=(x*(trap*dt)[:,:,None])[:,:,:,None]*B[:,:,None,:]
        if self.h:
            _,prev,key,val=self.h
            beta=(1-trap)*dt*alpha
            state=state+alpha[:,:,None,None]*prev+(val*beta[:,:,None])[:,:,:,None]*key[:,:,None,:]
        self.h=(phi,state,B,x)
        y=(state*C[:,:,None,:]).sum(-1)+x*self.D[None,:,None]
        return self.out(y.flatten(1)*F.silu(z))
