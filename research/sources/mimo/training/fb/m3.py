"""Online Mamba-3 MIMO. One independent recurrent stream per free vertex."""
import math
import os
MMA=os.getenv("NEDO_ARM")=="mma"
import torch
from torch import nn
import torch.nn.functional as F

class M3(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp=nn.Linear(96,234,bias=False)
        dt=torch.empty(3).uniform_(math.log(.001),math.log(.1)).exp()
        self.dt_bias=nn.Parameter(torch.log(torch.expm1(dt)))
        self.B_bias=nn.Parameter(torch.ones(3,4,4))
        self.C_bias=nn.Parameter(torch.ones(3,4,4))
        self.bn=nn.RMSNorm(4,eps=1e-5)
        self.cn=nn.RMSNorm(4,eps=1e-5)
        self.D=nn.Parameter(torch.ones(3))
        self.mimo_x=nn.Parameter(torch.full((3,4,32),.25))
        self.mimo_z=nn.Parameter(torch.ones(3,4,32))
        self.mimo_o=nn.Parameter(torch.full((3,4,32),.25))
        self.out=nn.Linear(96,96,bias=False)

    def forward(self,u,h,read=True):
        z,x,b,c,dt,a,l,ang=self.inp(u).float().split([96,96,16,16,3,3,3,1],-1)
        dt=F.softplus(dt+self.dt_bias)
        decay=(a.clamp_min(0)+(1-a.clamp_max(0)).reciprocal()).clamp_min(1e-4)
        alpha=(-dt*decay).exp()
        trap=l.sigmoid()
        phase,prev,key,val=h
        phi=phase+ang.tanh()*dt*math.pi
        co,si=phi.cos().unsqueeze(-1),phi.sin().unsqueeze(-1)
        def rot(t):
            p,q,r,s=t.unbind(-1)
            return torch.stack((p*co-r*si,q,p*si+r*co,s),-1)
        B=rot(self.bn(b.reshape(-1,4,4))[:,None]+self.B_bias)
        C=rot(self.cn(c.reshape(-1,4,4))[:,None]+self.C_bias)
        x=x.reshape(-1,3,32)
        if x.is_cuda and torch.is_grad_enabled():
            if MMA:
                from training.fb.m3_mma import fused
            else:
                from training.fb.m3_fast import fused
            y,state=fused(self,x,z.reshape(-1,3,32),B,C,dt,alpha,trap,prev,key,val,read)
        else:
            y,state=self.update(x,z.reshape(-1,3,32),B,C,dt,alpha,trap,prev,key,val)
        return (self.out(y.flatten(1)) if read else None),(phi,state,B,x)

    def update(self,x,z,B,C,dt,alpha,trap,prev,key,val):
        # FP32 trapezoidal recurrence. The rank reduction stays inside a vertex.
        def outer(v,k):
            p=v[:,:,None,:]*self.mimo_x
            return (p.unsqueeze(-1)*k.unsqueeze(-2)).sum(2)
        state=prev*alpha[:,:,None,None]+outer(x,B)*(trap*dt)[:,:,None,None]
        state=state+outer(val,key)*((1-trap)*dt*alpha)[:,:,None,None]
        y=(state[:,:,None]*C.unsqueeze(-2)).sum(-1)
        y=y+self.D[None,:,None,None]*x[:,:,None]*self.mimo_x
        return (y*F.silu(z[:,:,None]*self.mimo_z)*self.mimo_o).sum(2),state

def empty(n,device):
    return tuple(torch.zeros(n,*s,device=device) for s in [(3,),(3,32,4),(3,4,4),(3,32)])

class Window:
    def __init__(self,n,device):
        self.h=empty(n,device)
        self.seed=empty(n,device)
        self.u=torch.zeros(n,96,device=device)
        self.valid=torch.zeros(n,1,device=device,dtype=torch.bool)
    @torch.no_grad()
    def boundary(self,starting,continued,vertices):
        start=torch.tensor(starting,device=self.u.device).repeat_interleave(vertices)
        same=torch.tensor(continued,device=self.u.device).repeat_interleave(vertices)
        self.valid.masked_fill_(start[:,None],False)
        for j,v in enumerate(self.h):
            reset=start & ~same if j<2 else start
            v.masked_fill_(reset.view(-1,*([1]*(v.ndim-1))),0)
        for v in (*self.seed,self.u):
            v.masked_fill_(start.view(-1,*([1]*(v.ndim-1))),0)
    @torch.no_grad()
    def advance(self,out,keep,vertices):
        u,*hs=out
        ok=keep.flatten().repeat_interleave(vertices)
        self.valid.copy_(ok[:,None])
        self.u.copy_(torch.where(ok[:,None],u,0))
        for a,b,c in zip(self.seed,self.h,hs):
            a.copy_(b)
            b.copy_(torch.where(ok.view(-1,*([1]*(b.ndim-1))),c,0))
    def args(self):
        return self.h,self.seed,self.u,self.valid

def recurrent(cell,u,window):
    h,seed,prev,valid=window
    if torch.is_grad_enabled():
        # Re-evaluate the preceding cell for a two-correction VJP. The forward
        # state stays exactly on-policy. Boundary slots have no gradient link.
        _,past=cell(prev,seed,read=False)
        h=tuple(v+torch.where(valid.view(-1,*([1]*(v.ndim-1))),p-p.detach(),0)
                for v,p in zip(h,past))
    y,state=cell(u.float(),h)
    return y,(u.detach(),*(s.detach() for s in state))
