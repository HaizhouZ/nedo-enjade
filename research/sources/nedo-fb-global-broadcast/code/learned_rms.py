"""Per-node Attention RMS and one shared feature message per mesh."""
import os
import torch
import torch.nn.functional as F
from nedo.nn.network import LearnedOptimizer as DualHead, NormalizeBackward, free_rms, feature_channels, MIN_LOG_SCALE
from nedo.state import History

RANK=8
assert os.environ['RMS_ARM']=='global_broadcast'
RMS_CONFIG=dict(kind=os.environ['RMS_ARM'],rank=RANK,qk_features='global_normalized_history',
                feature_map='softplus',initial_keys='uniform',per_node_ring_gate=False,global_value_dim=8,shared_qk=True,global_value_source="norm1",message_pool="mean_of_normalized_queries")

class AttentionRMS(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.qk=torch.nn.Linear(9,2*RANK)
        with torch.no_grad():
            self.qk.weight[RANK:].zero_()
            self.qk.bias[RANK:].zero_()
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
        self.last_attn=attn.detach()
        rms=torch.where(G>tiny,G*attn.clamp_min(tiny).sqrt(),G)
        return rms,q,k,pair[:,:,1:].clamp_min(tiny)

def spatial_message(q,k,v,den):
    # Each sample is independent. KᵀV is B x 8 x 8. No N x N materialization.
    # Average the normalized rows before applying the shared K^T V.
    # Equivalent to averaging all output messages, independently per world.
    return (q/den).mean(dim=1,keepdim=True).bmm(k.transpose(1,2).bmm(v))

class LearnedOptimizer(DualHead):
    def __init__(self,**kwargs):
        super().__init__(**kwargs)
        self.normalizer=AttentionRMS()
        if len(self.blocks)!=1:
            raise ValueError("This ablation uses exactly one graph block")
        width=self.input_encoder[-1].out_features
        self.value_proj=torch.nn.Linear(width,RANK,bias=False)
        self.global_out=torch.nn.Linear(RANK,width,bias=False)
        torch.nn.init.zeros_(self.global_out.weight)

    def encode_spatial(self,features,graph,q,k,den):
        h=self.input_encoder(features.flatten(0,1).to(self.input_encoder[0].weight.dtype))
        block=self.blocks[0]
        z=block.norm1(h)
        local=block.projection(graph.neighbor_mean(z))
        value=self.value_proj(z).view_as(q)
        context=spatial_message(q,k,value,den)
        message=self.global_out(context[:,0])[:,None,:]
        self.last_local=local.detach()
        self.last_message=message.detach()
        h=((h+local).view(*q.shape[:2],-1)+message).flatten(0,1)
        h=h+block.mlp(block.norm2(h))
        hidden=self.output_norm(h)
        return hidden,torch.tanh(self.direction_head(hidden))

    def encode(self,*args,**kwargs):
        raise NotImplementedError("Use forward or encode_spatial with the shared attention kernel")

    def forward(self,*,gradient,history,pinned,graph):
        mask=pinned[None,:,None]
        raw=gradient.detach().masked_fill(mask,0)
        scale=history.log_scale.exp().clamp_min(torch.finfo(history.last_update.dtype).tiny)
        rms,q,k,den=self.normalizer(raw,history,mask,pinned,graph,scale)
        features=feature_channels(raw,history,mask,rms,scale)
        hidden,direction=self.encode_spatial(features,graph,q,k,den)
        hidden=hidden.reshape(*raw.shape[:2],-1)
        direction=NormalizeBackward.apply(direction.reshape_as(raw))
        ctrl=NormalizeBackward.apply(self.scale_controller(hidden.mean(1,keepdim=True)))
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
        t=self.last_message
        metrics.update(global_to_local_norm=t.norm()*(self.last_local.shape[0]//t.shape[0])**0.5/self.last_local.norm().clamp_min(1e-15),
                       global_state_rms=t.square().mean().sqrt(),
                       global_out_weight=self.global_out.weight.norm())
        if finite:
            metrics.update(value_grad=self.value_proj.weight.grad.norm(),
                           global_out_grad=self.global_out.weight.grad.norm())
        return dict(zip(metrics,torch.stack(list(metrics.values())).tolist()))

    def forward_packed(self,*args,**kwargs):
        raise NotImplementedError('Use the free-vertex WorldBatch forward')
