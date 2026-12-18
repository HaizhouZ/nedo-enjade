"""Direct physical V, sparse four-head local attention and one shared global query."""
import os,math,torch
from torch import nn
from nedo.nn.network import NormalizeBackward,MIN_LOG_SCALE
from nedo.state import History

ARM=os.environ['RMS_ARM']
assert ARM in ('linear','radial','soft8','poolonly')
RMS_CONFIG=dict(kind=ARM,heads=4,width_per_head=12,key_dim=4,force_unit_N=.01,displacement_unit_m=1e-5)
def prepare_edges(graph):
    # WorldBatch supplies one disjoint CSR graph for the batch, without self edges.
    n=graph.row_ptr.numel()-1
    ids=torch.arange(n,device=graph.row_ptr.device)
    dst=ids.repeat_interleave(graph.row_ptr.diff(),output_size=len(graph.neighbors))
    object.__setattr__(graph,'src_idx',torch.cat((graph.neighbors,ids)))
    object.__setattr__(graph,'dst_idx',torch.cat((dst,ids)))

def radial(h):
    # asinh(r)/r, analytically continued to 1 at r=0. Scale every channel alike.
    length=torch.linalg.vector_norm(h,dim=-1,keepdim=True)/math.sqrt(h.size(-1))
    r=length.clamp_min(1.e-6)
    return h*(torch.asinh(r)/r)

def local_mix(q,k,v,graph):
    src,dst=graph.src_idx,graph.dst_idx
    logits=(q.index_select(0,dst)*k.index_select(0,src)).sum(-1)*.5
    mx=q.new_full(q.shape[:2],-torch.inf)
    mx.scatter_reduce_(0,dst[:,None].expand_as(logits),logits.detach(),'amax',include_self=True)
    e=(logits-mx.index_select(0,dst)).exp()
    den=torch.zeros_like(mx).index_add_(0,dst,e)
    a=e/den.index_select(0,dst)
    return torch.zeros_like(v).index_add_(0,dst,v.index_select(0,src)*a[:,:,None])

def mlp(n):
    return nn.Sequential(nn.Linear(n,96),nn.SiLU(),nn.Linear(96,3))

class LearnedOptimizer(nn.Module):
    def __init__(self,width=96,depth=1,initial_scale=1.e-4):
        super().__init__()
        assert (width,depth)==(96,1)
        self.initial_scale=initial_scale
        self.qk=nn.Linear(9,32,bias=False)
        self.value=nn.Linear(9,48,bias=False)
        self.query=nn.Parameter(torch.zeros(48))
        self.direction_head=mlp(96)
        self.scale_head=mlp(48)
        for head in (self.direction_head,self.scale_head):
            nn.init.zeros_(head[-1].weight);nn.init.zeros_(head[-1].bias)
        nn.init.constant_(self.scale_head[-1].bias,math.log(3.))
        self.compress=ARM

    def initial_history(self,positions):
        return History.zeros(positions,self.initial_scale)

    def features(self,raw,history,graph):
        # Fixed unit conversion, independent of sample, vertex, batch and iteration.
        x=torch.cat((raw/.01,history.last_gradient/.01,history.last_update/1.e-5),dim=-1).flatten(0,1)
        q,k=self.qk(torch.asinh(x)).view(-1,2,4,4).unbind(1)
        v=self.value(x).view(-1,4,12)
        return local_mix(q,k,v,graph).view(*raw.shape[:2],48)

    def readout(self,h,compress):
        if compress is True:compress='radial'
        if compress is False:compress='linear'
        local=h
        if compress in ('radial','poolonly'):h=radial(h)
        if compress=='soft8':h=8*radial(h/8)
        if compress!='poolonly':local=h
        # One learned dot-product query, pooled independently along each mesh.
        scores=(h*self.query).sum(-1,keepdim=True)/math.sqrt(48)
        a=torch.softmax(scores,dim=1)
        pooled=(a*h).sum(1,keepdim=True)
        u=self.direction_head(torch.cat((local,pooled.expand_as(h)),dim=-1))
        l=self.scale_head(pooled)*.5
        return u,l,a

    def forward(self,*,gradient,history,pinned,graph):
        raw=gradient.detach().masked_fill(pinned[None,:,None],0)
        h=self.features(raw,history,graph)
        u,l,a=self.readout(h,self.compress)
        d=u.tanh()
        ctl=2*l.tanh()-1
        self.stat_d=d.detach()
        self.stat_l=l.detach()
        self.stat_a=a.detach()
        logs=(history.log_scale+NormalizeBackward.apply(ctl)).clamp_min(MIN_LOG_SCALE)
        dx=logs.exp()*NormalizeBackward.apply(d)
        return dx,History(raw,dx,logs)

    @torch.no_grad()
    def attention_stats(self,finite):
        metrics=dict(direction_saturated=(1-self.stat_d.square()<.02).float().mean(),
                     scale_saturated=(1-self.stat_l.tanh().square()<.02).float().mean(),
                     global_peak=self.stat_a.amax(1).mean())
        if finite:metrics.update(value_grad=self.value.weight.grad.norm(),qk_grad=self.qk.weight.grad.norm(),query_grad=self.query.grad.norm())
        return dict(zip(metrics,torch.stack(list(metrics.values())).tolist()))
