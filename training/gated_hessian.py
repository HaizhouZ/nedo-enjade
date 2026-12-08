"""Optional eight-vector residual for NeDO mean aggregation."""
import torch
from torch import nn


class HessianResidual(nn.Module):
    def __init__(self, width=96):
        super().__init__()
        self.down = nn.Linear(width, 24, bias=False)
        self.gate = nn.Parameter(torch.zeros(8))
        self.up = nn.Linear(24, width, bias=False)

    def forward(self, x, hessian):
        y = -hessian.neighbor_mean(self.down(x))
        gated = y.reshape(-1, 8, 3) * self.gate.to(y.dtype)[None, :, None]
        return self.up(gated.flatten(1))


class ResidualGraph:
    def __init__(self, mesh, hessian, residual):
        self.mesh = mesh
        self.hessian = hessian
        self.residual = residual

    def neighbor_mean(self, x):
        mean = self.mesh.neighbor_mean(x)
        return mean + self.residual(x, self.hessian).to(mean.dtype)


def attach_residual(model):
    # Keep the original initialization stream unchanged.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        model.hess8 = HessianResidual(model.width).to(next(model.parameters()).device)
