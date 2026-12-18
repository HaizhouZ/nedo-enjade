"""One learned direction, one learned fraction of its mass-metric line optimum."""
from pathlib import Path
import math
import torch
from torch import nn
from .protocol import CONFIG,read
from .linear import NormalizeBackward,features,History
from .upstream.nn.network import LearnedOptimizer

def projected_update(p, gradient, inertia, beta):
    # Use a common scale to avoid overflow before the two dot products. The
    # derivative w.r.t. that scale cancels exactly by degree-zero homogeneity.
    peak=p.detach().abs().amax((1,2),keepdim=True)
    q=p/torch.where(peak>0,peak,1.)
    curvature=(inertia*q.square()).sum((1,2),keepdim=True)
    slope=(q*gradient).sum((1,2),keepdim=True)
    coef=-beta*slope/torch.where(curvature>0,curvature,1.)
    return q*coef

def measured_scale(d,inertia,initial):
    # Deterministic history, computed solely from the applied displacement.
    peak=d.abs().amax((1,2),keepdim=True)
    q=d/torch.where(peak>0,peak,1.)
    length=peak*((inertia*q.square()).sum((1,2),keepdim=True)/inertia.sum(1,keepdim=True)).sqrt()
    return torch.where(length>0,length,initial)

class Projected(LearnedOptimizer):
    physics=False
    needs_inertia=True
    def __init__(self):
        super().__init__(width=CONFIG.width,depth=1,initial_scale=CONFIG.initial_scale)
        self.cfg=CONFIG
        self.scale_head[2]=nn.Linear(CONFIG.width,1)
        nn.init.zeros_(self.scale_head[2].weight)
        nn.init.constant_(self.scale_head[2].bias,math.log(.01/.99))
    def initial_history(self,x):
        return x.new_zeros((*x.shape[:-1],10))
    def forward(self,*,gradient,history,pinned,graph,inertia,q=None,trace=False):
        b,n,_=gradient.shape
        prior=torch.where(history[:,:1,9:]>0,history[:,:1,6:9],math.log(self.initial_scale))
        x,g=features(gradient,History(history[...,:3],history[...,3:6],prior),pinned)
        hidden=self.input_encoder(x.flatten(0,1))
        for layer in self.blocks:hidden=layer(hidden,graph)
        h=self.output_norm(hidden).reshape(b,n,-1)
        a=self.direction_head[1](self.direction_head[0](h))
        v=self.scale_head[1](self.scale_head[0](h.mean(1,keepdim=True)))
        # The residual connection prevents an all-zero direction at initialization.
        p=self.direction_head[2](a)+x[...,:3]
        beta=self.scale_head[2](v).sigmoid()
        d=NormalizeBackward.apply(projected_update(p,g,inertia,beta))
        length=measured_scale(d.detach(),inertia,self.initial_scale)
        self.next_scale=length.log().expand(-1,1,3)
        self.scale_ok=torch.isfinite(self.next_scale).all((1,2))
        self.beta=beta.detach()
        if trace:
            with torch.no_grad():
                def rms(t):return t.square().mean().sqrt()
                self.response_stats=torch.stack((rms(a),rms(v),rms(p),rms(x[...,6:]),
                    self.next_scale.min(),self.next_scale.max(),beta.mean(),p.abs().max(),
                    (history[:,:1,9:]==0).float().mean(),(~self.scale_ok).float().sum(),rms(x[...,3:6])))
            return d,None
        return d
    @torch.no_grad()
    def commit(self,history,gradient,applied,accepted,pinned):
        nxt=torch.cat([gradient,applied,self.next_scale.expand_as(applied),torch.ones_like(applied[...,:1])],-1)
        return torch.where(accepted[:,None,None],nxt,history)

def build_model(device,checkpoint=None):
    net=Projected().to(device)
    if checkpoint is not None:net.load_state_dict(checkpoint['network'],strict=True)
    return net

def load_eval(path,device='cuda',legacy=False):
    ck=read(Path(path),legacy=legacy)
    return build_model(device,ck).eval(),ck['step']
