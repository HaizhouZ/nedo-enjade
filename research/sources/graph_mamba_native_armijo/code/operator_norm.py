"""Normalize the joint value operator's Frobenius cotangent per instance."""
import torch
from nedo.nn.network import NormalizeBackward

MODE = 'joint_operator_frobenius_v1'

class _ValueNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, proposal, amplitude):
        ctx.save_for_backward(amplitude)
        return proposal

    @staticmethod
    def backward(ctx, normalized):
        (amp,) = ctx.saved_tensors
        # At zero input M x is identically zero for all parameters.
        valid=amp>0
        safe=torch.where(valid,amp,1.)
        return torch.where(valid,normalized/safe,0.),None

@torch.no_grad()
def value_norm(v, state):
    # Avoid materializing a dense M or concatenating large memory tensors.
    norms = [torch.linalg.vector_norm(t.flatten(1),dim=1) for t in (v,*state)]
    return torch.linalg.vector_norm(torch.stack(norms,1),dim=1).view(-1,1,1)

def normalize_operator(proposal, v, state):
    if not proposal.requires_grad:
        return proposal
    amplitude=value_norm(v,state)
    # Backward order matters: first g / ||g||, then divide by ||x||.
    return NormalizeBackward.apply(_ValueNorm.apply(proposal,amplitude))
