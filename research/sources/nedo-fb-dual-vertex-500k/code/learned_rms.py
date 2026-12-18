"""Parallel global and one-ring RMS inputs for the two-head attention GNN."""
from edge_attention import LocalAttention, prepare_edges
import torch
import torch.nn.functional as F
from nedo.nn.network import (LearnedOptimizer as DualHead, NormalizeBackward,
                             free_rms, soft_clip, MIN_LOG_SCALE)
from nedo.state import History

RANK=8
RMS_CONFIG=dict(kind='parallel_global_one_ring', input_width=15, local_heads=4,
                key_dim=4, local_value='norm1', pool='per_vertex_softplus_qk',
                scale_rank=RANK,scale_value='mlp_96_96_3',scale_history='per_vertex_xyz',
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
        self.scale_qk=torch.nn.Linear(self.width,2*RANK,bias=False)
        torch.nn.init.zeros_(self.scale_qk.weight[RANK:])

    def initial_history(self,positions):
        h=super().initial_history(positions)
        return History(h.last_gradient,h.last_update,h.log_scale.expand_as(positions).contiguous())

    def encode(self,features,graph):
        x=self.input_encoder(features)
        block=self.blocks[0]
        z=block.norm1(x)
        message=LocalAttention.apply(self.local_qk(z),z,graph)
        x=x+block.projection(message)
        x=x+block.mlp(block.norm2(x))
        hidden=self.output_norm(x)
        return hidden,self.direction_head(hidden).tanh()

    def vertex_control(self,hidden):
        # Normalize across vertices within each scene. The extra channel sums the weights.
        q,k=F.softplus(self.scale_qk(hidden)).chunk(2,dim=-1)
        v=self.scale_head(hidden)
        kv=k.transpose(1,2).bmm(torch.cat((v,torch.ones_like(v[:,:,:1])),dim=-1))
        pair=q.bmm(kv)
        logits=pair[:,:,:3]/pair[:,:,3:].clamp_min(torch.finfo(pair.dtype).tiny)
        return 2.0*torch.tanh(logits/2.0)-1.0

    def forward(self,*,gradient,history,pinned,graph):
        mask=pinned[None,:,None]
        raw=gradient.detach().masked_fill(mask,0)
        features=parallel_features(raw,history,pinned,graph)
        hidden,direction=self.encode(features.flatten(0,1),graph)
        hidden=hidden.reshape(*raw.shape[:2],-1)
        direction=NormalizeBackward.apply(direction.reshape_as(raw))
        ctrl=NormalizeBackward.apply(self.vertex_control(hidden))
        log_scale=(history.log_scale+ctrl.to(history.log_scale.dtype)).clamp_min(MIN_LOG_SCALE)
        self.last_control=ctrl.detach()
        self.last_logs=log_scale.detach()
        update=direction*log_scale.exp()
        return update,History(raw,update,log_scale)

    @torch.no_grad()
    def attention_stats(self,finite):
        metrics={}
        if finite:
            g=self.input_encoder[0].weight.grad
            metrics.update(global_input_grad=g[:,:6].norm(),local_input_grad=g[:,6:12].norm(),
                           history_dx_grad=g[:,12:].norm())
        metrics.update(scale_floor_fraction=(self.last_logs<=MIN_LOG_SCALE).float().mean())
        metrics.update(log_scale_spatial_std=self.last_logs.std(1,correction=0).mean(),
                       log_scale_max=self.last_logs.amax(),log_scale_min=self.last_logs.amin(),
                       scale_control_spatial_std=self.last_control.std(1,correction=0).mean(),
                       scale_control_saturation=((self.last_control+1).abs()>1.98).float().mean())
        if finite:
            metrics.update(local_q_grad=self.local_qk.weight.grad[:16].norm(),local_k_grad=self.local_qk.weight.grad[16:].norm(),
                           scale_q_grad=self.scale_qk.weight.grad[:RANK].norm(),scale_k_grad=self.scale_qk.weight.grad[RANK:].norm(),
                           scale_value_grad=self.scale_head[-1].weight.grad.norm())
        return dict(zip(metrics,torch.stack(list(metrics.values())).tolist()))

    def forward_packed(self,*args,**kwargs):
        raise NotImplementedError('Use the free-vertex WorldBatch forward')
