"""Local NeDO-FB model. Adapted from NeDO under Apache-2.0.
Predict local coefficients. Raw physical vectors supply directions and units.
"""

from typing import NamedTuple
import torch
from torch import nn
from .protocol import CONFIG, read


class History(NamedTuple):
    last_gradient: torch.Tensor
    last_update: torch.Tensor


def unit_group(a):
    # Shared scalar for three vectors at a vertex. No additive dimensional epsilon.
    peak = a.abs().amax((-1, -2), keepdim=True)
    x = a / torch.where(peak > 0, peak, 1.0)
    n = x.square().sum((-1, -2), keepdim=True).sqrt()
    return x / torch.where(n > 0, n, 1.0)


def features(gradient, action, local, defect, history, pinned):
    mask = pinned[None, :, None]
    g, old, v, av, z, e = (
        t.detach().masked_fill(mask, 0.0)
        for t in (
            gradient,
            history.last_gradient,
            history.last_update,
            action,
            -local,
            defect,
        )
    )
    forces = torch.stack((g, old, av), dim=-2)
    lengths = torch.stack((z, v, e), dim=-2)
    x = torch.cat((unit_group(forces), unit_group(lengths)), dim=-2)
    gram = (x @ x.mT).flatten(-2)
    return gram, g, torch.stack((z, e, v), dim=-2)


class NormalizeBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x

    @staticmethod
    def backward(ctx, g):
        peak = g.abs().amax((1, 2), keepdim=True)
        h = g / torch.where(peak > 0, peak, 1.0)
        norm = h.square().sum((1, 2), keepdim=True).sqrt()
        return h / torch.where(norm > 0, norm, 1.0)


class Block(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.norm1 = nn.LayerNorm(w)
        self.projection = nn.Linear(w, w)
        self.norm2 = nn.LayerNorm(w)
        self.mlp = nn.Sequential(nn.Linear(w, 4 * w), nn.GELU(), nn.Linear(4 * w, w))

    def forward(self, x, graph):
        x = x + self.projection(graph.neighbor_mean(self.norm1(x)))
        return x + self.mlp(self.norm2(x))


class NeDOFB(nn.Module):
    def __init__(self):
        super().__init__()
        w = CONFIG.width
        self.input_encoder = nn.Sequential(nn.Linear(36, w), nn.SiLU(), nn.Linear(w, w))
        self.blocks = nn.ModuleList(Block(w) for _ in range(CONFIG.depth))
        self.output_norm = nn.LayerNorm(w)
        self.direction_head = nn.Sequential(nn.Linear(w, w), nn.SiLU(), nn.Linear(w, 3))

    def initial_history(self, x):
        return History(torch.zeros_like(x), torch.zeros_like(x))

    def forward(self, *, gradient, action, local, defect, history, pinned, graph):
        x, g, basis = features(gradient, action, local, defect, history, pinned)
        x = self.input_encoder(x.flatten(0, 1))
        for block in self.blocks:
            x = block(x, graph)
        hidden = self.output_norm(x).reshape(*g.shape[:2], -1)
        coeff = self.direction_head(hidden)
        proposal = NormalizeBackward.apply((coeff.unsqueeze(-1) * basis).sum(-2))
        # Exact equilibrium has no usable search direction. No threshold on small forces.
        disabled = pinned[None, :, None] | (g == 0).all((1, 2), keepdim=True)
        dx = proposal.masked_fill(disabled, 0.0)
        return dx, History(g, dx)


def build_model(device, checkpoint=None):
    net = NeDOFB().to(device)
    if checkpoint is not None:
        net.load_state_dict(checkpoint["network"], strict=True)
    return net


def load_eval(path, device="cuda"):
    checkpoint = read(path)
    return build_model(device, checkpoint).eval(), checkpoint["step"]
