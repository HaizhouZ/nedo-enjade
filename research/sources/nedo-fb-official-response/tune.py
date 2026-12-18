"""Calibration only, for the unmodified 9-input NeDO LearnedOptimizer."""
from contextlib import contextmanager
from normalize import features
import nedo.nn.network as nn
import math
import torch
ROBUST={'cap6':-.25,'cap8':-.25,'smooth6':16.}
CONFIGS={'cap6':(6.,1.),'cap8':(8.,1.),'smooth6':(6.,1.),'local8':(8.,1.),'local10':(10.,1.),'local12':(12.,1.),'slight8':(8.,1.0625),'gentle':(6.,1.125),'eight_low':(8.,1.125),'mild':(6.,1.25),'slight':(6.,1.0625),'hist125':(6.,1.5,1.25),'hist112':(6.,1.5,1.125),'hist8':(8.,1.5,1.25),'baseline':(0.,1.),'local6':(6.,1.),'temp15':(0.,1.5),'joint6':(6.,1.5),
         'joint8':(8.,1.5),'joint4':(4.,1.5),'joint6low':(6.,1.375)}
# Recenter the existing scale controller around its neutral output (log 3).
# The network, weights on disk, and learned feature count stay unchanged.
COLD={
    'balanced':(8.,1.125,.25,1.5,-.25),
    'head_only':(0.,1.125,.25,1.5,0.),
    'start8':(0.,1.,.125,1.,0.),
    'pair8':(6.,1.,.125,1.,-.25),
    'ctrl8':(0.,1.,.125,2.,0.),
    'both8':(6.,1.25,.125,2.,-.25),
    'both4':(6.,1.25,.25,2.,-.25),
    'control4':(0.,1.,.25,1.,0.),
    'pair4':(6.,1.,.25,1.,-.25),
    'both8raw':(0.,1.25,.125,2.,0.),
    'soft8':(6.,1.25,.125,2.,16.),
}
@contextmanager
def calibrated(net,name='baseline'):
    """Apply to an existing LearnedOptimizer inside an isolated process.
    Keep the context active while initializing history and running inference.
    Roll back on exit. Do not switch settings inside a captured CUDA graph.
    """
    if name in ('tangent','tail3','tail6'):
        from response import response
        k=3. if name=='tail3' else 6.
        with response(net,k=k,activation='tangent',tail=name!='tangent',direction_temperature=1.):
            yield net
        return
    if name=='original_start':
        from response import response
        with response(net,activation='leaky',direction_temperature=1.,initial_multiplier=1.):
            yield net
        return
    if name=='leaky6':
        from response import legacy_response
        with legacy_response(net):
            yield net
        return
    if name in ('leaky8','algebraic6'):
        from response import response
        kind='leaky' if name.startswith('leaky') else 'algebraic'
        with response(net,k=float(name[-1]),activation=kind, direction_temperature=1.):
            yield net
        return
    if name in ('cold6','cold8','cold6a'):
        from response import response
        with response(net,k=8. if name=='cold8' else 6.,initial_multiplier=.125 if name=='cold6a' else .25):
            yield net
        return
    if name in COLD:
        k,d,init,t,r=COLD[name]
        extra=1.
    else:
        k,d,*mem=CONFIGS[name]
        init,t,r=d,1.,ROBUST.get(name,0.)
        extra=mem[0] if mem else 1.
    original=nn.feature_channels
    prev_scale=net.initial_scale
    final=net.direction_head[-1]
    ctrl=net.scale_head[-1]
    cw,cb=ctrl.weight.detach().clone(),ctrl.bias.detach().clone()
    w,b=final.weight.detach().clone(),final.bias.detach().clone()
    try:
        if k>0:nn.feature_channels=lambda g,h,m,rms,s:features(g,h,m,rms,s*extra,k,.5,r)
        if d!=1:
            with torch.no_grad():
                final.weight.div_(d)
                final.bias.div_(d)
        if t!=1:
            with torch.no_grad():
                ctrl.weight.div_(t)
                ctrl.bias.sub_(math.log(3.)).div_(t).add_(math.log(3.))
        net.initial_scale=prev_scale*init
        yield net
    finally:
        nn.feature_channels=original
        if d!=1:
            with torch.no_grad():
                final.weight.copy_(w)
                final.bias.copy_(b)
        if t!=1:
            with torch.no_grad():
                ctrl.weight.copy_(cw)
                ctrl.bias.copy_(cb)
        net.initial_scale=prev_scale
