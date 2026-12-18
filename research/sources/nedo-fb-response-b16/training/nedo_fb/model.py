"""Response calibration of the original 9-input NeDO graph, native FB and two heads."""
import math
from pathlib import Path
import torch
from .protocol import CONFIG,read
from .upstream.nn.network import (LearnedOptimizer,free_rms,soft_clip,NormalizeBackward,MIN_LOG_SCALE)

JOIN=math.atanh(math.sqrt(1.-CONFIG.derivative_floor))

def tangent_activation(x):
    bounded=x.clamp(-JOIN,JOIN)
    return bounded.tanh()+CONFIG.derivative_floor*(x-bounded)

def normalized_features(g,prev,last,rms,scale,mask):
    r2=rms.square()
    count=(3*(~mask).sum()).clamp_min(1)
    rest=r2-g.abs().amax((1,2),keepdim=True).square()/count
    base=torch.minimum(r2,torch.maximum(r2/16.,rest/.75)).sqrt()
    prev=prev.masked_fill(mask,0.)
    pair=(.5*(g.square().sum(-1,keepdim=True)+prev.square().sum(-1,keepdim=True))).sqrt()
    den=torch.maximum(base,.5*(base+pair/CONFIG.local_k)).clamp_min(torch.finfo(g.dtype).tiny)
    return torch.cat([soft_clip(g/den),soft_clip(prev/den),soft_clip(last.masked_fill(mask,0.)/scale)],-1)

class DualHead(LearnedOptimizer):
    physics=False
    def __init__(self):
        super().__init__(width=96,depth=1,initial_scale=CONFIG.initial_scale)
    def initial_history(self,x):
        # Previous gradient, applied trial displacement, log-scale and history-valid bit.
        # Only the two three-vectors and current force are network inputs.
        return x.new_zeros(*x.shape[:-1],10)
    def forward(self,*,gradient,history,pinned,graph,q=None,trace=False):
        b,n,_=gradient.shape
        mask=pinned[None,:,None]
        prev,last=history[...,:3],history[...,3:6]
        logs=torch.where(history[:,:1,9:]>0,history[:,:1,6:9],math.log(self.initial_scale))
        cold=(prev==0).all((1,2),keepdim=True)&(last==0).all((1,2),keepdim=True)
        g=gradient.detach().masked_fill(mask,0.)
        rms=free_rms(g,pinned)
        f=normalized_features(g,prev,last,rms,logs.exp().clamp_min(torch.finfo(g.dtype).tiny),mask)
        x=self.input_encoder(f.flatten(0,1))
        for block in self.blocks:
            x=block(x,graph)
        hidden=self.output_norm(x)
        raw=self.direction_head(hidden).view(b,n,3)
        direction=NormalizeBackward.apply(tangent_activation(raw))
        pooled=hidden.view(b,n,-1).mean(1,keepdim=True)
        # Preserve the exact forward. Balance only the two contributions to the trunk.
        if self.training:
            pooled=pooled.detach()+CONFIG.shared_scale_grad*(pooled-pooled.detach())
        z=self.scale_head(pooled)
        center=math.log(3.)
        z=torch.where(cold,(z-center)/CONFIG.cold_temperature+center,z)
        control=NormalizeBackward.apply(2.*torch.tanh(z/2.)-1.)
        log_scale=(logs+control).clamp_min(MIN_LOG_SCALE)
        self.next_scale=log_scale.detach()
        d=log_scale.exp()*direction
        if trace:
            with torch.no_grad():
                peak=g.abs().flatten(1).argmax(1,keepdim=True)
                u=raw.flatten(1).gather(1,peak)
                self.response_stats=torch.stack((
                    (1.-u.tanh().square()).clamp_min(CONFIG.derivative_floor).mean(),
                    (u.abs()>JOIN).float().mean(),
                    (1.-(z*.5).tanh().square()).amin(),
                    cold.float().mean(),log_scale.min(),log_scale.max()))
            return d,None
        return d
    @torch.no_grad()
    def commit(self,history,gradient,applied,accepted,pinned):
        nxt=torch.cat((gradient,applied,self.next_scale.expand_as(applied),torch.ones_like(applied[...,:1])),-1)
        return torch.where(accepted[:,None,None],nxt,history)

def build_model(device,checkpoint=None):
    net=DualHead().to(device)
    if checkpoint is not None:net.load_state_dict(checkpoint['network'],strict=True)
    return net
def load_eval(path,device='cuda',legacy=False):
    ck=read(Path(path),legacy=legacy)
    return build_model(device,ck).eval(),ck['step']
