"""Opt-in calibration for the original NeDO 9-input LearnedOptimizer, dense batches only.

Use after loading a checkpoint, before creating histories or capturing graphs.
No new weights, no changes to official imports, solver, merit, or backprop rules.
The original parameter state_dict is compatible in both directions.
"""
from contextlib import contextmanager
from types import MethodType
import math
import torch
from nedo.nn.network import MIN_LOG_SCALE,NormalizeBackward,free_rms,soft_clip
from nedo.state import History


def base_square(g,mask,rms):
    count=(3*(~mask).sum()).clamp_min(1)
    base2=rms.square()
    # Bound the effect of a single free force component on the other vertices.
    # For a component with over 1/4 of sum(g²), use the remaining sum / 0.75,
    # with the original RMS/4 as a floor for one-sparse states.
    rest2=base2-g.abs().amax((1,2),keepdim=True).square()/count
    return torch.minimum(base2,torch.maximum(base2/16,rest2/.75))


def inputs(g,h,mask,rms,scale,k,*,fixed_base=None,tail=False):
    prev=h.last_gradient.masked_fill(mask,0.)
    base2=base_square(g,mask,rms) if fixed_base is None else fixed_base
    pair2=.5*(g.square().sum(-1,keepdim=True)+prev.square().sum(-1,keepdim=True))
    if tail:
        # Leave typical force features unchanged. Above k times the corrected
        # RMS, the normalized pair magnitude becomes 2*k*q/(k+q) for q=pair/R.
        base=base2.sqrt()
        denom=torch.maximum(base,.5*(base+pair2.sqrt()/k))
    else:
        denom=(base2+pair2/(k*k)).sqrt()
    denom=denom.clamp_min(torch.finfo(g.dtype).tiny)
    return torch.cat((soft_clip(g/denom),soft_clip(prev/denom),
                      soft_clip(h.last_update.masked_fill(mask,0.)/scale)),dim=-1)


def cold_start(h):
    return (h.last_gradient==0).all((1,2),keepdim=True)&(h.last_update==0).all((1,2),keepdim=True)


SLOPE_FLOOR=.03
JOIN=math.atanh(math.sqrt(1.-SLOPE_FLOOR))


def tangent_activation(u):
    # The tangent at the two points where tanh' reaches the requested slope.
    # torch.clamp passes d/dx=1 at the join, making both one-sided slopes agree.
    clipped=u.clamp(-JOIN,JOIN)
    return clipped.tanh()+SLOPE_FLOOR*(u-clipped)


def _forward(net,*,gradient,history,pinned,graph):
    # Same layers, operation order, log-scale floor and two per-sample VJPs
    # as the reference LearnedOptimizer.forward and encode at 5f9e94f.
    batch,n,_=gradient.shape
    k,td,ts=net._response_constants
    mask=pinned[None,:,None]
    g=gradient.detach().masked_fill(mask,0.)
    scale=history.log_scale.exp().clamp_min(torch.finfo(history.last_update.dtype).tiny)
    f=inputs(g,history,mask,free_rms(g,pinned),scale,k,tail=net._response_tail)
    x=net.input_encoder(f.flatten(0,1).to(net.input_encoder[0].weight.dtype))
    for block in net.blocks:
        x=block(x,graph)
    x=net.output_norm(x)
    cold=cold_start(history)
    u=net.direction_head(x).reshape(batch,n,3)
    if net._response_activation=='tangent':
        direction=tangent_activation(u)
    elif net._response_activation=='leaky':
        # A 3% linear component gives a true derivative floor. No STE.
        direction=.97*u.tanh()+.03*u
    elif net._response_activation=='algebraic':
        direction=u*torch.rsqrt(1.+u.square())
    else:
        direction=torch.tanh(torch.where(cold,u/td,u))
    direction=NormalizeBackward.apply(direction)
    z=net.scale_head(x.reshape(batch,n,-1).mean(1,keepdim=True))
    center=math.log(3.)
    z=torch.where(cold,(z-center)/ts+center,z)
    ctrl=NormalizeBackward.apply(2.*torch.tanh(z/2.)-1.)
    logs=(history.log_scale+ctrl.to(history.log_scale.dtype)).clamp_min(MIN_LOG_SCALE)
    d=logs.exp()*direction
    return d,History(g,d,logs)


@contextmanager
def response(net,*,k=6.,direction_temperature=2.,scale_temperature=3.,initial_multiplier=.25,activation="tanh",tail=False):
    """Local, reversible calibration. Recapture CUDA graphs when changing settings."""
    if hasattr(net,'_response_constants') or 'forward' in net.__dict__:
        raise ValueError('Expected an unmodified LearnedOptimizer')
    if net.input_encoder[0].in_features!=9:
        raise ValueError('Expected NeDO 9-input optimizer')
    settings=(k,direction_temperature,scale_temperature,initial_multiplier)
    if not all(math.isfinite(c) and c>0 for c in settings):
        raise ValueError('Calibration constants must be finite and positive')
    if activation not in ("tanh","leaky","algebraic","tangent"):
        raise ValueError('Unsupported direction activation')
    before=net.initial_scale
    net._response_tail=tail
    net._response_activation=activation
    net.initial_scale=before*initial_multiplier
    net._response_constants=settings[:3]
    net.forward=MethodType(_forward,net)
    try:
        yield net
    finally:
        del net.forward,net._response_constants,net._response_activation,net._response_tail
        net.initial_scale=before


def legacy_response(net):
    """Reproduce the leaky6 experiment. The caller must use the returned context manager.

    Use only with the ordinary 9-input forward on the recorded SOC-FB model.
    For continuation after the context, discard its histories and captured graphs.
    """
    return response(net,k=6.,direction_temperature=1.,scale_temperature=3.,
                    initial_multiplier=.25,activation='leaky')
