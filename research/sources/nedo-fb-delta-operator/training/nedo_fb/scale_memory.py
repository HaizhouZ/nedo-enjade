"""A small per-instance memory for the learned log-scale update.
Adapted from Gated DeltaNet-2 eqs 9,11,12 (arXiv:2605.22791v2).
No temporal convolution. One recurrent edit per outer iteration.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .upstream.nn.network import LearnedOptimizer,node_features,free_rms,NormalizeBackward,MIN_LOG_SCALE
from .upstream.state import History

class ScaleMemory(nn.Module):
    keys=8
    values=32
    def __init__(self,width):
        super().__init__()
        self.proj=nn.Linear(width+1,4*self.keys+3*self.values,bias=False)
        self.log_rate=nn.Parameter(torch.zeros(self.keys))
        self.dt_bias=nn.Parameter(torch.full((self.keys,),math.log(math.expm1(.1))))
        self.norm=nn.RMSNorm(self.values,eps=1e-5)
        self.out=nn.Linear(self.values,width,bias=False)
    def forward(self,h,force_rms,memory):
        # force_rms is in N. log1p is invertible on [0,infinity).
        token=torch.cat([h,torch.log1p(force_rms)],-1)
        K,V=self.keys,self.values
        q,k,v,erase,write,rate,gate=self.proj(token).split([K,K,V,K,V,K,V],-1)
        q=F.normalize(F.silu(q),dim=-1,eps=1e-6)
        k=F.normalize(F.silu(k),dim=-1,eps=1e-6)
        # All gates, memory and log decay run in FP32.
        dt=F.softplus(rate.float()+self.dt_bias)
        alpha=torch.exp(-self.log_rate.exp()*dt)
        b,w=erase.sigmoid(),write.sigmoid()
        decayed=alpha.transpose(1,2)*memory
        old=(decayed*(k*b).transpose(1,2)).sum(1,keepdim=True)
        updated=decayed+k.transpose(1,2)*(w*F.silu(v)-old)
        read=(updated*q.transpose(1,2)).sum(1,keepdim=True)
        return self.out(self.norm(read)*F.silu(gate)),updated

def edit_log_scale(previous, target, raw_rate):
    """Minimize ||x - previous||^2 + softplus(raw_rate) ||x - target||^2."""
    tau=F.softplus(raw_rate.float())
    return previous+(tau/(1.+tau))*(target-previous)


class NativeDual(LearnedOptimizer):
    def __init__(self,cfg):
        super().__init__(width=cfg.width,depth=1,initial_scale=cfg.initial_scale)
        self.cfg=cfg
        self.physics=False
        self.memory=ScaleMemory(cfg.width) if cfg.arm in ('delta','edit') else None
        if cfg.arm=='edit':
            self.write_rate=nn.Linear(cfg.width,3)
            nn.init.zeros_(self.write_rate.weight)
            nn.init.constant_(self.write_rate.bias,math.log(math.expm1(1.)))
            nn.init.zeros_(self.scale_head[2].bias)
    def initial_history(self,x):
        return x.new_zeros((*x.shape[:-1],10))
    def initial_memory(self,x):
        return x.new_zeros((len(x),ScaleMemory.keys,ScaleMemory.values))
    def forward(self,*,gradient,history,pinned,graph,q=None,trace=False,memory=None):
        b,n,_=gradient.shape
        prev=torch.where(history[:,:1,9:]>0,history[:,:1,6:9],math.log(self.initial_scale))
        h=History(history[...,:3],history[...,3:6],prev)
        x,g=node_features(gradient=gradient,history=h,pinned=pinned)
        h0=self.input_encoder(x.flatten(0,1))
        for block in self.blocks:h0=block(h0,graph)
        hidden=self.output_norm(h0)
        u=self.direction_head[1](self.direction_head[0](hidden))
        raw=self.direction_head[2](u).view(b,n,3)
        direction=NormalizeBackward.apply(raw.tanh())
        pooled=hidden.reshape(b,n,-1).mean(1,keepdim=True)
        v=self.scale_head[1](self.scale_head[0](pooled))
        if self.memory is not None:
            if memory is None:raise ValueError('Pass explicit per-instance memory')
            residual,updated=self.memory(pooled,free_rms(g,pinned),memory)
            self.next_memory=updated.detach()
            v=v+residual
        raw_z=self.scale_head[2](v)
        if self.cfg.arm=='edit':
            origin=math.log(self.initial_scale)
            desired=raw_z+origin
            new=edit_log_scale(prev,desired,self.write_rate(v))
            logs=NormalizeBackward.apply(new).clamp_min(MIN_LOG_SCALE)
            delta=logs-prev
        else:
            delta=NormalizeBackward.apply(2.*torch.tanh(raw_z/2.)-1.)
            logs=(prev+delta).clamp_min(MIN_LOG_SCALE)
        self.next_scale=logs.detach()
        scale=logs.exp()
        self.scale_ok=torch.isfinite(scale).all((1,2))
        if self.memory is not None:
            self.scale_ok=self.scale_ok & torch.isfinite(self.next_memory).all((1,2))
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
