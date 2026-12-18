"""Candidate for a training-only controller backward pass. Does not install itself.
No derivative change to the raw objective is claimed: as in NeDO the returned
vector is a per-example rescaling of the VJP, not the unnormalized derivative.
The feature projection, direction head and state update are unchanged.
"""
import torch

def scale_vjp(z,grad,*,only_inward=False):
    # The derivative of 2*tanh(z/2)-1 equals 4 exp(-|z|)/(1+exp(-|z|))^2.
    # In contrast to 1-tanh(z/2)^2 this stays computable when tanh rounds to 1.
    # Scale logits have shape [batch,1,3] or [batch,3] (one controller per mesh).
    a=z.abs()
    logd=-a-2*torch.log1p(torch.exp(-a))
    m=grad.abs().log()+logd
    high=m.amax(dim=-1,keepdim=True)
    t=grad.sign()*torch.exp(m-torch.where(high.isneginf(),0.,high))
    n=t.square().sum(dim=-1,keepdim=True).sqrt()
    unit=t/torch.where(n==0,1.,n)
    if not only_inward:
        return unit
    # An unconditional rescaling would also amplify signals that push an
    # already saturated logit farther out. Keep the ordinary gain when
    # descent won't reduce squared logit norm to first order.
    p=grad.abs().amax(dim=-1,keepdim=True)
    v=grad/torch.where(p==0,1.,p)
    l=v.square().sum(dim=-1,keepdim=True).sqrt()
    old=v/torch.where(l==0,1.,l)*(4.*logd.exp())
    return torch.where((unit*z).sum(dim=-1,keepdim=True)>0,unit,old)

class _Controller(torch.autograd.Function):
    @staticmethod
    def forward(ctx,z,only_inward):
        ctx.save_for_backward(z)
        ctx.only_inward=only_inward
        return 2.*torch.tanh(z/2.)-1.
    @staticmethod
    def backward(ctx,g):
        return scale_vjp(ctx.saved_tensors[0],g,only_inward=ctx.only_inward),None

def controller(z,*,only_inward=False):
    return _Controller.apply(z,only_inward)
