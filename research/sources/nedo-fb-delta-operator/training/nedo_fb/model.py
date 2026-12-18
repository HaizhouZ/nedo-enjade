"""Graph-conditioned per-vertex delta rule with a linear physical query."""
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from .protocol import CONFIG, read
from .linear import Block, NormalizeBackward


def update(state, key, value, beta, query):
    """Shapes (...,3,6), (...,6), (...,3), (...,1), (...,6)."""
    innovation = value - (state * key.unsqueeze(-2)).sum(-1)
    new = state + (beta * innovation).unsqueeze(-1) * key.unsqueeze(-2)
    return new, (new * query.unsqueeze(-2)).sum(-1)


def rms(x, count):
    # All entries are already zero at pinned vertices.
    peak = x.abs().amax((1,2), keepdim=True)
    scaled = x / torch.where(peak > 0, peak, 1.)
    return peak * (scaled.square().sum((1,2), keepdim=True) / count).sqrt()


def observations(gradient, history, pinned):
    mask = pinned[None,:,None]
    r = (-gradient.detach()).masked_fill(mask, 0)
    prev = history[...,:3].masked_fill(mask, 0)
    last = history[...,3:6].masked_fill(mask, 0)
    count = (3 * (~pinned).sum()).clamp_min(1)
    # A simultaneous positive rescaling of r, prev and last leaves K,V,beta unchanged.
    sr = rms(r,count)
    sr = torch.where(sr > 0, sr, rms(prev,count))
    sr = torch.where(sr > 0, sr, 1.)
    sd = rms(last,count)
    x = torch.cat((r/sr, prev/sr, last/torch.where(sd > 0,sd,1.)), -1)
    return x,r


class DeltaOperator(nn.Module):
    physics=False
    def __init__(self, cfg=CONFIG):
        super().__init__()
        self.cfg=cfg
        w=cfg.width
        self.input_encoder=nn.Sequential(nn.Linear(9,w),nn.SiLU(),nn.Linear(w,w))
        self.blocks=nn.ModuleList([Block(w)])
        self.output_norm=nn.LayerNorm(w)
        self.controller=nn.Sequential(nn.Linear(w,w),nn.SiLU(),nn.Linear(w,10))
        # A nonzero key is essential for the first value gradient.
        # Zero values and a neutral gate make the cold, untrained operator zero.
        with torch.no_grad():
            self.controller[-1].weight[6:].zero_()
            self.controller[-1].bias[6:].zero_()

    def initial_history(self,x):
        # previous RHS, last actual displacement, matrix (row-major), valid bit
        return x.new_zeros((*x.shape[:-1],25))

    def forward(self, *, gradient, history, pinned, graph, trace=False):
        b,n,_=gradient.shape
        x,r=observations(gradient,history,pinned)
        hidden=self.input_encoder(x.flatten(0,1))
        for block in self.blocks:
            hidden=block(hidden,graph)
        hidden=self.output_norm(hidden).reshape(b,n,-1)
        pred=self.controller(hidden)
        key=F.normalize(pred[...,:6],dim=-1,eps=self.cfg.key_eps)
        value=pred[...,6:9]*self.cfg.value_unit_m_per_N
        beta=pred[...,9:10].sigmoid()
        # Parallel to the hidden-feature aggregation; both use the same one-hop graph.
        near=graph.neighbor_mean(r.flatten(0,1)).reshape_as(r)
        query=torch.cat((r,near),-1)
        state=history[...,6:24].reshape(b,n,3,6)
        state,d=update(state,key,value,beta,query)
        self.next_state=state.detach().flatten(2).masked_fill(pinned[None,:,None],0)
        self.state_ok=torch.isfinite(self.next_state).all((1,2))
        d=NormalizeBackward.apply(d.masked_fill(pinned[None,:,None],0))
        if trace:
            with torch.no_grad():
                def size(t):return t.square().mean().sqrt()
                self.response_stats=torch.stack((
                    size(value),size(state),size(d),size(x[...,6:]),beta.mean(),
                    beta.amin(),beta.amax(),state.abs().amax(),
                    (history[:,0,24]==0).float().mean(),(~self.state_ok).float().sum(),
                    size(x[...,3:6])))
            return d,None
        return d

    @torch.no_grad()
    def commit(self,history,gradient,applied,accepted,pinned):
        nxt=torch.cat((-gradient,applied,self.next_state,torch.ones_like(applied[...,:1])),-1)
        nxt=nxt.masked_fill(pinned[None,:,None],0)
        return torch.where(accepted[:,None,None],nxt,history)


def build_model(device,checkpoint=None):
    net=DeltaOperator().to(device)
    if checkpoint is not None:net.load_state_dict(checkpoint['network'],strict=True)
    return net


def load_eval(path,device='cuda',legacy=False):
    ck=read(Path(path),legacy=legacy)
    return build_model(device,ck).eval(),ck['step']
