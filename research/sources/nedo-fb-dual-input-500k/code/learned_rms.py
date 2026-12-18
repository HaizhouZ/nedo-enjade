"""Parallel global and one-ring RMS inputs for the two-head attention GNN."""
from edge_attention import LocalAttention, prepare_edges
import torch
from nedo.nn.network import (LearnedOptimizer as DualHead, NormalizeBackward,
                             free_rms, soft_clip, MIN_LOG_SCALE)
from nedo.state import History

RMS_CONFIG=dict(kind='parallel_global_one_ring', input_width=15, local_heads=4,
                key_dim=4, local_value='norm1', pool='normalized_single_query',
                includes_self=True, contact_edges=False, zero_ring='global')

def parallel_features(raw, history, pinned, graph):
    """WorldBatch packs only free vertices, with disjoint adjacency per scene."""
    b,n,_=raw.shape
    if graph.row_ptr.numel()!=b*n+1:
        raise ValueError("Expected one CSR row for each packed free vertex")
    global_rms=free_rms(raw,pinned)
    relative=raw/global_rms
    ms=relative.square().mean(-1,keepdim=True).reshape(-1,1)
    degree=graph.row_ptr.diff().reshape(-1,1)
    ring_ms=((ms+degree*graph.neighbor_mean(ms))/(degree+1)).view(b,n,1)
    local_rms=global_rms*torch.where(ring_ms>0,ring_ms,1.).sqrt()
    local_rms=local_rms.clamp_min(torch.finfo(raw.dtype).tiny)
    previous=history.last_gradient
    step=history.log_scale.exp().clamp_min(torch.finfo(raw.dtype).tiny)
    return soft_clip(torch.cat((relative,previous/global_rms,
                                raw/local_rms,previous/local_rms,
                                history.last_update/step),dim=-1))

class LearnedOptimizer(DualHead):
    def __init__(self,**kwargs):
        super().__init__(**kwargs)
        self.input_encoder[0]=torch.nn.Linear(15,self.width)
        assert self.width==96 and len(self.blocks)==1
        self.local_qk=torch.nn.Linear(96,32,bias=False)
        torch.nn.init.zeros_(self.local_qk.weight[16:])
        self.pool_query=torch.nn.Parameter(torch.zeros(96))

    def encode(self,features,graph):
        x=self.input_encoder(features)
        block=self.blocks[0]
        z=block.norm1(x)
        message=LocalAttention.apply(self.local_qk(z),z,graph)
        x=x+block.projection(message)
        x=x+block.mlp(block.norm2(x))
        hidden=self.output_norm(x)
        return hidden,self.direction_head(hidden).tanh()

    def pool_hidden(self,hidden):
        scores=(hidden*self.pool_query).sum(-1,keepdim=True)*(96**-.5)
        w=scores.softmax(dim=1)
        self.pool_weights=w.detach()
        return (hidden*w).sum(1,keepdim=True)

    def forward(self,*,gradient,history,pinned,graph):
        mask=pinned[None,:,None]
        raw=gradient.detach().masked_fill(mask,0)
        features=parallel_features(raw,history,pinned,graph)
        hidden,direction=self.encode(features.flatten(0,1),graph)
        hidden=hidden.reshape(*raw.shape[:2],-1)
        direction=NormalizeBackward.apply(direction.reshape_as(raw))
        ctrl=NormalizeBackward.apply(self.scale_controller(self.pool_hidden(hidden)))
        log_scale=(history.log_scale+ctrl.to(history.log_scale.dtype)).clamp_min(MIN_LOG_SCALE)
        update=direction*log_scale.exp()
        return update,History(raw,update,log_scale)

    @torch.no_grad()
    def attention_stats(self,finite):
        metrics={}
        if finite:
            g=self.input_encoder[0].weight.grad
            metrics.update(global_input_grad=g[:,:6].norm(),local_input_grad=g[:,6:12].norm(),
                           history_dx_grad=g[:,12:].norm())
        metrics.update(global_peak=self.pool_weights.amax(1).mean(),pool_effective_fraction=(self.pool_weights.square().sum(1)*self.pool_weights.size(1)).reciprocal().mean())
        if finite:
            metrics.update(local_q_grad=self.local_qk.weight.grad[:16].norm(),local_k_grad=self.local_qk.weight.grad[16:].norm(),pool_query_grad=self.pool_query.grad.norm())
        return dict(zip(metrics,torch.stack(list(metrics.values())).tolist()))

    def forward_packed(self,*args,**kwargs):
        raise NotImplementedError('Use the free-vertex WorldBatch forward')
