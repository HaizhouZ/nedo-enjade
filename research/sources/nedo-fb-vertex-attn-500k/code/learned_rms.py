"""Learned input RMS, one-hop graph weights and per-vertex scale attention."""
from edge_attention import LocalAttention,prepare_edges
import torch
import torch.nn.functional as F
from nedo.nn.network import LearnedOptimizer as DualHead, NormalizeBackward, free_rms, feature_channels, MIN_LOG_SCALE
from nedo.state import History

RANK=8
RING=False
RMS_CONFIG=dict(kind='vertex_scale_attention',local_heads=4,key_dim=4,local_value='norm1',pool='per_vertex_softplus_qk',scale_rank=8,scale_value='mlp_96_96_3',scale_history='per_vertex_xyz',rank=RANK,qk_features='global_normalized_history',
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
        scale=history.log_scale.exp().clamp_min(torch.finfo(history.last_update.dtype).tiny)
        rms=self.normalizer(raw,history,mask,pinned,graph,scale)
        features=feature_channels(raw,history,mask,rms,scale)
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
        m=self.normalizer
        factors=m.last_attn.sqrt()
        metrics=dict(attn_rms_over_global=factors.mean(),attn_rms_spatial_std=factors.std(1,correction=0).mean())
        if finite:
            q,k=m.qk.weight.grad.chunk(2,dim=0)
            metrics.update(query_grad=q.norm(),key_grad=k.norm())
        if m.local is not None:
            metrics.update(ring_mean=m.last_gate.mean(),ring_spatial_std=m.last_gate.std(1,correction=0).mean())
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
