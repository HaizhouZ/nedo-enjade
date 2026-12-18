"""Input normalization for existing NeDO fields. No model parameters or extra inputs."""
import torch
import nedo.nn.network as nn

def features(g,h,mask,rms,scale,K,history_weight,robust):
    old=h.last_gradient.masked_fill(mask,0.)
    # Joint units for the two forces at each free vertex. One shared
    # denominator retains both the force directions and the secant ratio.
    z=(1-history_weight)*g.square().sum(-1,keepdim=True)+history_weight*old.square().sum(-1,keepdim=True)
    # Robust option suppresses the influence of distant spikes.
    base2=rms.square()
    if robust < 0:
        # Set a cap on the largest component's share of the RMS, leaving
        # ordinary states unchanged. Never increase ordinary features >4x.
        count=((~mask).sum()*3).clamp_min(1)
        other=base2-g.abs().amax((1,2),keepdim=True).square()/count
        base2=torch.minimum(base2,torch.maximum(base2/16,other/(1.+robust)))
    elif robust:
        x=g/rms
        x=x*torch.rsqrt(1.+x.square()/(robust*robust))
        base2=base2*x.square().sum((1,2),keepdim=True)/((~mask).sum()*3).clamp_min(1)
    denom=torch.sqrt(base2+z/(K*K)).clamp_min(torch.finfo(g.dtype).tiny)
    return torch.cat((nn.soft_clip(g/denom),nn.soft_clip(old/denom),
                      nn.soft_clip(h.last_update.masked_fill(mask,0.)/scale)),-1)
