"""One-hop vector messages. Same input and units as the direct GNN control."""

import torch
from torch import nn
from .model import Block, History, NormalizeBackward
from .protocol import CONFIG


def pairs(vectors):
    a, b, c = vectors.unbind(-2)
    return torch.stack(((a * b).sum(-1), (a * c).sum(-1), (b * c).sum(-1)), dim=-1)


def inputs(local, graph):
    # Three vector channels and their messages. Scalar channels see magnitudes
    # (absolute, not divided by a sample statistic) and relative orientations.
    other = graph.neighbor_mean(local.reshape(-1, 9)).view_as(local)
    vectors = torch.cat([local, other], dim=-2)
    lengths = vectors.norm(dim=-1)
    unit = vectors / torch.where(lengths > 0, lengths, 1.0).unsqueeze(-1)
    if CONFIG.probe != "vector":
        lengths = lengths.log1p()
        vectors = lengths.unsqueeze(-1) * unit
    a, b = unit.split(3, dim=-2)
    features = torch.cat([lengths, pairs(a), pairs(b), (a * b).sum(-1)], dim=-1)
    return features, vectors


class VectorGNN(nn.Module):
    def __init__(self):
        super().__init__()
        w = CONFIG.width
        self.input_encoder = nn.Sequential(nn.Linear(15, w), nn.SiLU(), nn.Linear(w, w))
        self.blocks = nn.ModuleList(Block(w) for _ in range(CONFIG.depth))
        self.output_norm = nn.LayerNorm(w)
        self.direction_head = nn.Sequential(nn.Linear(w, w), nn.SiLU(), nn.Linear(w, 6))
        nn.init.normal_(self.direction_head[-1].weight, std=1e-4)
        nn.init.zeros_(self.direction_head[-1].bias)
        self.context = (
            nn.Linear(4, w, bias=False) if CONFIG.probe == "context" else None
        )

    def initial_history(self, x):
        return History(torch.zeros_like(x), torch.zeros_like(x))

    def forward(self, *, gradient, history, pinned, graph, scales=None, **unused):
        g = gradient.detach().masked_fill(pinned[None, :, None], 0.0)
        local = torch.stack(
            (
                g / CONFIG.force_unit_N,
                history.last_gradient / CONFIG.force_unit_N,
                history.last_update / CONFIG.displacement_unit_m,
            ),
            dim=-2,
        )
        features, vectors = inputs(local, graph)
        x = self.input_encoder(features.flatten(0, 1))
        if self.context is not None:
            x = x + self.context(scales.flatten(0, 1))
        for block in self.blocks:
            x = block(x, graph)
        weights = self.direction_head(self.output_norm(x)).view(*g.shape[:2], 6, 1)
        if getattr(self, "cutmsg", False):
            assert not self.training
            weights, vectors = weights[..., :3, :], vectors[..., :3, :]
        dx = CONFIG.displacement_unit_m * (weights * vectors).sum(-2)
        off = pinned[None, :, None] | (g == 0).all((1, 2), keepdim=True)
        dx = NormalizeBackward.apply(dx.masked_fill(off, 0.0))
        return dx, History(g, dx)
