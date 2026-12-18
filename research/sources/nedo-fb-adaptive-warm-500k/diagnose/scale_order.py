"""Alternative normalization, only for the detached-direction and scale-head VJP audit."""
import torch
from stable_scale import controller
from nedo.nn.network import NormalizeBackward,MIN_LOG_SCALE,node_features
from nedo.state import History

def measure(net,inputs,reorder):
    gradient=inputs['gradient']
    h=inputs['history']
    b,n,_=gradient.shape
    feat,raw=node_features(gradient=gradient,history=h,pinned=inputs['pinned'])
    hidden,direction=net.encode(feat.flatten(0,1),inputs['graph'])
    direction=NormalizeBackward.apply(direction.reshape(b,n,3))
    pooled=hidden.reshape(b,n,-1).mean(1,keepdim=True)
    z=net.scale_head(pooled)
    if reorder in ("stable","inward"):
        inc=controller(z,only_inward=reorder=="inward")
    else:
        v=NormalizeBackward.apply(z) if reorder else z
        inc=2.*torch.tanh(v/2.)-1.
        if not reorder:inc=NormalizeBackward.apply(inc)
    ls=(h.log_scale+inc.to(h.log_scale.dtype)).clamp_min(MIN_LOG_SCALE)
    d=ls.exp()*direction
    return d,History(raw,d,ls),z
