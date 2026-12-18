"""Response calibration of the original 9-input NeDO graph, native FB and two heads."""
import math
from pathlib import Path
import torch
from .protocol import CONFIG,read
from . import activation_check as tails
from .upstream.nn.network import (LearnedOptimizer,free_rms,soft_clip,NormalizeBackward,MIN_LOG_SCALE)

def normalized_features(g,prev,last,rms,scale,mask,independent=False,protect_current=False):
    r2=rms.square()
    count=(3*(~mask).sum()).clamp_min(1)
    rest=r2-g.abs().amax((1,2),keepdim=True).square()/count
    base=torch.minimum(r2,torch.maximum(r2/16.,rest/.75)).sqrt()
    prev=prev.masked_fill(mask,0.)
    if independent:
        def feature(a):
            local=a.square().sum(-1,keepdim=True).sqrt()
            den=torch.maximum(base,.5*(base+local/CONFIG.local_k)).clamp_min(torch.finfo(a.dtype).tiny)
            return soft_clip(a/den)
        return torch.cat([feature(g),feature(prev),soft_clip(last.masked_fill(mask,0.)/scale)],-1)
    pair=(.5*(g.square().sum(-1,keepdim=True)+prev.square().sum(-1,keepdim=True))).sqrt()
    den=torch.maximum(base,.5*(base+pair/CONFIG.local_k)).clamp_min(torch.finfo(g.dtype).tiny)
    current=den
    if protect_current:
        # Do not let a larger historical gradient reduce the current feature.
        # Retain the original shared denominator for all remaining features.
        own=g.square().sum(-1,keepdim=True).sqrt()
        current=torch.minimum(den,torch.maximum(base,.5*(base+own/CONFIG.local_k))).clamp_min(torch.finfo(g.dtype).tiny)
    return torch.cat([soft_clip(g/current),soft_clip(prev/den),soft_clip(last.masked_fill(mask,0.)/scale)],-1)

class DualHead(LearnedOptimizer):
    physics=False
    tail_calibration=False
    unit_calibration=False
    separate_local=False
    protect_current=False
    def __init__(self):
        super().__init__(width=96,depth=1,initial_scale=CONFIG.initial_scale)
        # Stable addresses shared by the forward and optimizer CUDA graphs.
        # Statistics are never read by the inference path.
        self.register_buffer('readout_peaks', torch.zeros(2,3), persistent=False)

    @torch.no_grad()
    def project_observed(self):
        # For each output row, scale weight and bias together. This bounds the
        # logit on the last observed features before the next gradient update.
        # No claim about unseen features. No clipping or surrogate backward.
        for head, peak, limit, center in ((self.direction_head, self.readout_peaks[0], CONFIG.direction_peak, 0.),
                                  (self.scale_head, self.readout_peaks[1], CONFIG.scale_peak, math.log(3.))):
            factor = limit / peak.clamp_min(limit)
            head[-1].weight.mul_(factor[:, None])
            head[-1].bias.sub_(center).mul_(factor).add_(center)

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
        f=normalized_features(g,prev,last,rms,logs.exp().clamp_min(torch.finfo(g.dtype).tiny),mask,self.separate_local,self.protect_current)
        x=self.input_encoder(f.flatten(0,1))
        for block in self.blocks:
            x=block(x,graph)
        hidden=self.output_norm(x)
        raw=self.direction_head(hidden).view(b,n,3)
        direction=NormalizeBackward.apply(tails.unit_direction(raw) if self.unit_calibration else tails.direction(raw) if self.tail_calibration else raw.tanh())
        pooled=hidden.view(b,n,-1).mean(1,keepdim=True)
        # Preserve the exact forward. Balance only the two contributions to the trunk.
        if self.training:
            pooled=pooled.detach()+CONFIG.shared_scale_grad*(pooled-pooled.detach())
        scale_raw=self.scale_head(pooled)
        z=scale_raw
        center=math.log(3.)
        z=torch.where(cold,(z-center)/CONFIG.cold_temperature+center,z)
        ctrl_value=tails.scale(z/2.) if self.tail_calibration else torch.tanh(z/2.)
        control=NormalizeBackward.apply(2.*ctrl_value-1.)
        log_scale=(logs+control).clamp_min(MIN_LOG_SCALE)
        self.next_scale=log_scale.detach()
        d=log_scale.exp()*direction
        if trace:
            with torch.no_grad():
                peak=g.abs().flatten(1).argmax(1,keepdim=True)
                u=raw.flatten(1).gather(1,peak)
                self.readout_peaks[0].copy_(raw.abs().amax((0,1)))
                self.readout_peaks[1].copy_((scale_raw-center).abs().amax((0,1)))
                dir_slope=tails.unit_slope(u) if self.unit_calibration else tails.direction_slope(u) if self.tail_calibration else 1.-u.tanh().square()
                ctrl_slope=(tails.scale_slope(z*.5) if self.tail_calibration else 1.-(z*.5).tanh().square()) / torch.where(cold,CONFIG.cold_temperature,1.)
                self.response_stats=torch.stack((
                    dir_slope.mean(),
                    (u.abs()>CONFIG.direction_peak).float().mean(),
                    ctrl_slope.amin(),cold.float().mean(),log_scale.min(),log_scale.max(),
                    self.readout_peaks[0].amax(), self.readout_peaks[1].amax(),
                    (ctrl_slope<1.e-4).float().mean(),(log_scale<=MIN_LOG_SCALE).float().mean(),
                    (dir_slope<.02).float().mean()))
            return d,None
        return d
    @torch.no_grad()
    def commit(self,history,gradient,applied,accepted,pinned,*,alpha=None):
        logs=self.next_scale
        if alpha is not None:
            # An accepted d' = alpha*d has scale alpha*s and the same direction.
            # A zero-length line-search rejection commits no new GNN history.
            positive=alpha>0.
            accepted=accepted & positive
            factor=torch.where(positive,alpha,torch.ones_like(alpha)).to(applied.dtype)
            logs=(logs+factor.log()[:,None,None]).clamp_min(MIN_LOG_SCALE)
        nxt=torch.cat((gradient,applied,logs.expand_as(applied),torch.ones_like(applied[...,:1])),-1)
        return torch.where(accepted[:,None,None],nxt,history)

def build_model(device,checkpoint=None):
    net=DualHead().to(device)
    if checkpoint is not None:net.load_state_dict(checkpoint['network'],strict=True)
    return net
def load_eval(path,device='cuda',legacy=False):
    ck=read(Path(path),legacy=legacy)
    return build_model(device,ck).eval(),ck['step']
