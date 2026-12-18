"""Learned input RMS, one-hop graph weights and per-mesh scale pooling."""
from edge_attention import LocalAttention,prepare_edges
import torch
import torch.nn.functional as F
from nedo.nn.network import LearnedOptimizer as DualHead, NormalizeBackward, free_rms, feature_channels, MIN_LOG_SCALE
from nedo.state import History

RANK=8
RING=False
RMS_CONFIG=dict(kind='triple_attention',local_heads=4,key_dim=4,local_value='norm1',pool='normalized_single_query',rank=RANK,qk_features='global_normalized_history',
                feature_map='softplus',initial_keys='uniform',per_node_ring_gate=RING)

class AttentionRMS(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.qk=torch.nn.Linear(9,2*RANK)
        self.local=torch.nn.Linear(9,1) if RING else None
        with torch.no_grad():
            self.qk.weight[RANK:].zero_()
            self.qk.bias[RANK:].zero_()
            if RING:
                self.local.weight.zero_()
                self.local.bias.zero_()

    def forward(self,raw,history,mask,pinned,graph,scale):
        # WorldBatch packs only free vertices. B is a set of disconnected instances.
        B,N,_=raw.shape
        if graph.row_ptr.numel()!=B*N+1:
            raise ValueError('Expected the disjoint free-vertex graph')
        G=free_rms(raw,pinned)
        x=feature_channels(raw,history,mask,G,scale)
        q,k=F.softplus(self.qk(x)).chunk(2,dim=-1)
        # Relative mean squares avoid overflow. The physical scale is restored below.
        value=(raw/G).square().mean(-1,keepdim=True)
        kv=k.transpose(1,2).bmm(torch.cat((value,torch.ones_like(value)),dim=2))
        pair=q.bmm(kv)
        tiny=torch.finfo(raw.dtype).tiny
        attn=pair[:,:,:1]/pair[:,:,1:].clamp_min(tiny)
        if self.local is not None:
            v=value.view(-1,1)
            deg=(graph.row_ptr[1:]-graph.row_ptr[:-1]).view(-1,1)
            ring=((v+deg*graph.neighbor_mean(v))/(1+deg)).view(B,N,1)
            gate=self.local(x).sigmoid()
            factor=(1-gate)*attn+gate*ring
            self.last_gate=gate.detach()
        else:
            factor=attn
        self.last_attn=attn.detach()
        return torch.where(G>tiny,G*factor.clamp_min(tiny).sqrt(),G)

class LearnedOptimizer(DualHead):
    def __init__(self,**kwargs):
        super().__init__(**kwargs)
        self.normalizer=AttentionRMS()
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
        scale=history.log_scale.exp().clamp_min(torch.finfo(history.last_update.dtype).tiny)
        rms=self.normalizer(raw,history,mask,pinned,graph,scale)
        features=feature_channels(raw,history,mask,rms,scale)
        hidden,direction=self.encode(features.flatten(0,1),graph)
        hidden=hidden.reshape(*raw.shape[:2],-1)
        direction=NormalizeBackward.apply(direction.reshape_as(raw))
        ctrl=NormalizeBackward.apply(self.scale_controller(self.pool_hidden(hidden)))
        log_scale=(history.log_scale+ctrl.to(history.log_scale.dtype)).clamp_min(MIN_LOG_SCALE)
        update=direction*log_scale.exp()
        return update,History(raw,update,log_scale)

    @torch.no_grad()
    def attention_stats(self,finite):
        m=self.normalizer
        factors=m.last_attn.sqrt()
        metrics=dict(attn_rms_over_global=factors.mean(),attn_rms_spatial_std=factors.std(1,correction=0).mean())
        if finite:
            q,k=m.qk.weight.grad.chunk(2,dim=0)
            metrics.update(query_grad=q.norm(),key_grad=k.norm())
        if m.local is not None:
            metrics.update(ring_mean=m.last_gate.mean(),ring_spatial_std=m.last_gate.std(1,correction=0).mean())
        metrics.update(global_peak=self.pool_weights.amax(1).mean(),pool_effective_fraction=(self.pool_weights.square().sum(1)*self.pool_weights.size(1)).reciprocal().mean())
        if finite:
            metrics.update(local_q_grad=self.local_qk.weight.grad[:16].norm(),local_k_grad=self.local_qk.weight.grad[16:].norm(),pool_query_grad=self.pool_query.grad.norm())
        return dict(zip(metrics,torch.stack(list(metrics.values())).tolist()))

    def forward_packed(self,*args,**kwargs):
        raise NotImplementedError('Use the free-vertex WorldBatch forward')
