"""Unsaturated linear-v1, sharing the original layers, inputs and per-head VJPs."""
from pathlib import Path
import math
import torch
from torch.nn import functional as F
from .protocol import CONFIG,read,REGULARIZATION
from .linear import History, NeDOFB, NormalizeBackward, features


class RegularizedBranch(torch.autograd.Function):
    """Identity forward. Per-sample VJP as in linear-v1 plus an explicit
    per-example quadratic activation penalty on branches with a nonzero VJP.
    Its radius is the norm where the penalty matches the unit training signal.
    """
    @staticmethod
    def forward(ctx, x, radius):
        ctx.radius=radius
        ctx.save_for_backward(x)
        return x
    @staticmethod
    def backward(ctx, g):
        (x,)=ctx.saved_tensors
        unit=NormalizeBackward.backward(ctx,g)
        active=g.abs().amax((1,2),keepdim=True)>0
        return unit+torch.where(active,x/ctx.radius,0.),None


class JointBranch(torch.autograd.Function):
    """Normalize the physical pair together before adding activation regularization."""
    @staticmethod
    def forward(ctx,u,z,ru,rz):
        ctx.radii=(ru,rz)
        ctx.save_for_backward(u,z)
        return u,z
    @staticmethod
    def backward(ctx,gu,gz):
        u,z=ctx.saved_tensors
        ru,rz=ctx.radii
        peak=torch.maximum(gu.abs().amax((1,2),True),gz.abs().amax((1,2),True))
        good=peak>0
        peak=torch.where(good,peak,1.)
        a=gu/peak
        b=gz/peak
        size=(a.square().sum((1,2),True)+b.square().sum((1,2),True)).sqrt()
        den=torch.where(good,size,1.)
        return (a/den+torch.where(good,u/ru,0.),b/den+torch.where(good,z/rz,0.),None,None)


class LinearAblation(NeDOFB):
    physics=False
    def __init__(self, cfg=CONFIG):
        super().__init__()
        self.cfg=cfg

    def initial_history(self,x):
        return x.new_zeros((*x.shape[:-1],10))

    def unpack(self,h):
        start=math.log(self.initial_scale)
        return History(h[...,:3],h[...,3:6],
                       torch.where(h[:,:1,9:]>0,h[:,:1,6:9],start))

    def forward(self,*,gradient,history,pinned,graph,q=None,trace=False):
        h=self.unpack(history)
        x,_=features(gradient,h,pinned)
        b,n,_=gradient.shape
        embedded=self.input_encoder(x.flatten(0,1))
        for block in self.blocks:
            embedded=block(embedded,graph)
        hidden=self.output_norm(embedded).reshape(b,n,-1)
        u=self.direction_head[1](self.direction_head[0](hidden))
        v=self.scale_head[1](self.scale_head[0](hidden.mean(1,keepdim=True)))
        if self.cfg.head_rms:
            u=F.rms_norm(u,(self.cfg.width,),eps=1e-5)
            v=F.rms_norm(v,(self.cfg.width,),eps=1e-5)
        direction=self.direction_head[2](u)
        delta=self.scale_head[2](v)
        if self.cfg.arm in REGULARIZATION:
            reg_direction,reg_scale=REGULARIZATION[self.cfg.arm]
            direction=(RegularizedBranch.apply(direction,.2*math.sqrt(3*n)) if reg_direction
                       else NormalizeBackward.apply(direction))
            delta=(RegularizedBranch.apply(delta,1.25) if reg_scale
                   else NormalizeBackward.apply(delta))
        elif self.cfg.arm in ("penalty","half"):
            direction=RegularizedBranch.apply(direction,.2*math.sqrt(3*n))
            delta=RegularizedBranch.apply(delta,1.25)
        elif self.cfg.arm in ("joint","both"):
            direction,delta=JointBranch.apply(direction,delta,.2*math.sqrt(3*n),1.25)
        else:
            direction=NormalizeBackward.apply(direction)
            delta=NormalizeBackward.apply(delta)
        prev=h.log_scale
        if self.cfg.retention!=1.:
            origin=math.log(self.initial_scale)
            prev=origin+self.cfg.retention*(prev-origin)
        logs=prev+delta
        self.next_scale=logs.detach()
        scale=logs.exp()
        self.scale_ok=(torch.isfinite(scale)&(scale>=torch.finfo(scale.dtype).tiny)).all((1,2))
        d=direction*scale
        if trace:
            with torch.no_grad():
                def rms(a):return a.square().mean().sqrt()
                self.response_stats=torch.stack((
                    rms(u),rms(v),rms(direction),rms(x[...,6:]),
                    logs.amin(),logs.amax(),delta.abs().amax(),direction.abs().amax(),
                    (history[:,:1,9:]==0).float().mean(),(~self.scale_ok).float().sum(),
                    rms(x[...,3:6])))
            return d,None
        return d

    @torch.no_grad()
    def commit(self,history,gradient,applied,accepted,pinned):
        nxt=torch.cat((gradient,applied,self.next_scale.expand_as(applied),torch.ones_like(applied[...,:1])),-1)
        return torch.where(accepted[:,None,None],nxt,history)

def build_model(device,checkpoint=None):
    from .scale_memory import NativeDual
    net=(NativeDual(CONFIG) if CONFIG.arm in ("native","delta","edit") else LinearAblation()).to(device)
    if checkpoint is not None:net.load_state_dict(checkpoint['network'],strict=True)
    return net

def load_eval(path,device='cuda',legacy=False):
    ck=read(Path(path),legacy=legacy)
    return build_model(device,ck).eval(),ck['step']
