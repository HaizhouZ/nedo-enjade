"""One-hop graph kernels with an optional Mamba-3-style iteration state."""
import torch
import torch.nn.functional as F
from torch import nn
from nedo.nn.network import NormalizeBackward

H, R, WIDTH = 8, 4, 96

def control_features(v, old, last):
    # All three vectors have units sqrt(energy). No cross-vertex statistic.
    context = torch.cat((v, old, last), -1)
    length = context.norm(dim=-1, keepdim=True)
    return context / torch.where(length > 0, length, 1.)

def rotate(x, theta):
    a,b = x.chunk(2,dim=-2)
    c,s = theta.cos(),theta.sin()
    return torch.cat((c*a-s*b,s*a+c*b),dim=-2)

def residual_readout(v,raw):
    # v = D^{-1/2} r. Map a learned deviation smoothly into the open ball
    # centered on v/2 with relative radius 0.45. The output scale is physical.
    center=0.5*v
    delta=raw-center
    radius2=(.45**2)*v.square().sum(-1,keepdim=True)
    denom=radius2+delta.square().sum(-1,keepdim=True)
    positive=radius2>0
    ratio=radius2/denom.clamp_min(torch.finfo(v.dtype).tiny)
    factor=torch.where(positive,torch.sqrt(torch.where(positive,ratio,1.)),0.)
    return center+delta*factor

class GraphPolicy(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.sensitivity=model.endswith('-soc')
        self.contract=model.startswith("contract-")
        kind,scale=model.removeprefix("contract-").removesuffix('-soc').split('-')
        assert kind in ('linear','mamba') and scale in ('trace','axis','row')
        self.model=model
        self.recurrent=kind=='mamba'
        self.trace=scale=='trace'
        self.rows=scale=='row'
        self.control=nn.Sequential(nn.Linear(9,WIDTH),nn.SiLU(),nn.Linear(WIDTH,WIDTH),nn.SiLU())
        self.project=nn.Linear(WIDTH, 2*H*R+WIDTH+(4*H if self.recurrent else 0))
        self.bc_norm=nn.RMSNorm(R,eps=1e-5)
        self.value=nn.Linear(2*H*3,WIDTH,bias=False)
        self.out=nn.Linear(WIDTH,3,bias=False)
        nn.init.normal_(self.out.weight,std=.003)
        if self.recurrent:
            self.dt_bias=nn.Parameter(torch.linspace(-3.,-.5,H))
    def empty(self,b,n,like):
        return tuple(like.new_zeros(b,n,H,R,3) for _ in range(2 if self.recurrent else 0))
    def forward(self,r,old,dx,diag,graph,state):
        # Input r = -gradient. The same diagonal is used on both sides.
        b,n,_=r.shape
        if self.trace:diag=diag.mean(-1,keepdim=True)
        inv=diag.rsqrt()
        v=r*inv
        u=control_features(v,old*inv,dx/inv)
        z=self.project(self.control(u)).flatten(0,1)
        bc,gate=z[:,:2*H*R], z[:,2*H*R:2*H*R+WIDTH]
        key,query=self.bc_norm(bc.reshape(-1,2,H,R)).unbind(1)
        value=v.reshape(-1,1,3)
        # Factorized local attention: sum K_j V_j^T on the graph, then read with Q_i.
        kv=key.unsqueeze(-1)*value.unsqueeze(-2)
        field=graph.neighbor_mean(kv.flatten(1)).view_as(kv)
        future=()
        if self.recurrent:
            h,prev=(m.flatten(0,1) for m in state)
            dt,a,trap,angle=z[:,-4*H:].reshape(-1,4,H).unbind(1)
            dt=F.softplus(dt+self.dt_bias)[...,None,None]
            decay=torch.exp(-dt*(.0001+F.softplus(a)[...,None,None]))
            mix=torch.sigmoid(trap)[...,None,None]
            phase=torch.pi*angle.tanh()[...,None,None]*dt
            # Exact exponential-trapezoidal carry for the complex diagonal transition.
            carry=rotate(h+dt*(1-mix)*prev,phase)
            hnext=decay*carry+dt*mix*field
            future=(hnext.unflatten(0,(b,n)),field.unflatten(0,(b,n)))
            field=hnext
        read=(query.unsqueeze(-1)*field).mean(-2)
        # Independent self and neighbor transforms per head. No output normalization.
        local=value.expand(-1,H,-1)
        features=self.value(torch.cat((local,read),-1).flatten(1))
        gates=2*gate.sigmoid()
        raw=self.out(features*gates).view(b,n,3)
        proposal=(residual_readout(v,raw) if self.contract else raw)*inv
        return NormalizeBackward.apply(proposal),future

class Rollout:
    """Persistent per-world state. State and force history are frame-local."""
    def __init__(self,net,rest):
        self.net=net
        self.r=torch.zeros_like(rest)
        self.dx=torch.zeros_like(rest)
        self.memory=net.empty(*rest.shape[:2],rest)
    @torch.no_grad()
    def reset(self,ids):
        idx=list(ids)
        for t in (self.r,self.dx,*self.memory): t[idx]=0
    def predict(self,r,diag,graph,sel):
        old,dx,*mem=(x.index_select(0,sel) for x in (self.r,self.dx,*self.memory))
        result,future=self.net(r,old,dx,diag,graph,mem)
        return result,(r,result,*future)
    @torch.no_grad()
    def accept(self,sel,values):
        for target,src in zip((self.r,self.dx,*self.memory),values,strict=True):
            target.index_copy_(0,sel,src)

def optimizers(net,cfg,rate):
    groups={'adamw':[],'muon':[]}
    for p in net.parameters():
        groups['muon' if p.ndim==2 and p is not net.out.weight and cfg.optimizer=='muon' else 'adamw'].append(p)
    opts={'adamw':torch.optim.AdamW(groups['adamw'],lr=rate,weight_decay=cfg.weight_decay,
                                    fused=True,capturable=True)}
    if groups['muon']:
        opts['muon']=torch.optim.Muon(groups['muon'],lr=rate,weight_decay=cfg.weight_decay,
                                      adjust_lr_fn='match_rms_adamw')
    return opts
