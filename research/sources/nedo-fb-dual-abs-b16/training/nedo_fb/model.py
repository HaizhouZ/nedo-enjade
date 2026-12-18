"""NeDO LearnedOptimizer with one extra, zero-initialized input feature."""
import math
from pathlib import Path
import torch
from torch import nn
from .protocol import CONFIG,read
from .upstream.nn.network import (LearnedOptimizer, free_rms, feature_channels, NormalizeBackward, MIN_LOG_SCALE)
from .upstream.state import History

class DualHead(LearnedOptimizer):
    physics=False
    def __init__(self,absolute=True):
        super().__init__(width=96, depth=1, initial_scale=1e-4)
        self.absolute=absolute
        if absolute:
            layer=self.input_encoder[0]
            layer.weight=nn.Parameter(torch.nn.functional.pad(layer.weight.detach(),(0,1)))
            layer.in_features=10
    def import_reference(self,weights):
        d=dict(weights)
        if self.absolute:
            d['input_encoder.0.weight']=torch.nn.functional.pad(d['input_encoder.0.weight'],(0,1))
        self.load_state_dict(d,strict=True)
    def initial_history(self,x):
        return x.new_zeros(*x.shape[:-1],10)
    def forward(self,*,gradient,history,pinned,graph,q=None,trace=False):
        batch,vertices,_=gradient.shape
        mask=pinned[None,:,None]
        prev=History(history[...,:3],history[...,3:6],
            torch.where(history[:,:1,9:]>0,history[:,:1,6:9],math.log(self.initial_scale)))
        g=gradient.detach().masked_fill(mask,0.)
        size=free_rms(g,pinned)
        x=feature_channels(g,prev,mask,size,prev.log_scale.exp().clamp_min(torch.finfo(g.dtype).tiny))
        if self.absolute:
            # RMS in newtons. Only an input, never an output multiplier.
            x=torch.cat((x,torch.log1p(size / CONFIG.force_reference_N).expand(batch,vertices,1)),-1)
        hidden,direction=self.encode(x.flatten(0,1),graph)
        direction=NormalizeBackward.apply(direction.reshape(batch,vertices,3))
        control=self.scale_controller(hidden.reshape(batch,vertices,-1).mean(1,keepdim=True))
        log_scale=(prev.log_scale+NormalizeBackward.apply(control)).clamp_min(MIN_LOG_SCALE)
        self.next_scale=log_scale.detach()
        d=log_scale.exp()*direction
        return (d,None) if trace else d
    @torch.no_grad()
    def commit(self,history,gradient,applied,accepted,pinned):
        nxt=torch.cat((gradient,applied,self.next_scale.expand_as(applied),torch.ones_like(applied[...,:1])),-1)
        return torch.where(accepted[:,None,None],nxt,history)
def build_model(device,checkpoint=None):
    model=DualHead(CONFIG.probe=='absolute').to(device)
    if checkpoint is not None:model.load_state_dict(checkpoint['network'])
    return model
def load_eval(path,device='cuda',legacy=False):
    ck=read(Path(path),legacy=legacy)
    return build_model(device,ck).eval(),ck['step']
