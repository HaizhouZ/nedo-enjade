"""Reference GNN for the two tied local2/review2 programs. No physics solver.
Positional units are not learned. q, root and graph are the existing NeDO inputs.
The architecture certificate applies to effective weights in the declared box.
"""

import torch
from torch import nn


def fuse(x, h):
    """Joint zero maps to zero. The AD convention there is a zero VJP for this channel."""
    scale = torch.maximum(x.abs().amax(-1, True), h.abs().amax(-1, True))
    # The scale cancels identically. Detach only this numerical change of coordinates.
    scale = torch.where(scale > 0, scale, 1.0).detach()
    u, v = x / scale, h / scale
    xx = (u * u).sum(-1, True)
    xh = (u * v).sum(-1, True)
    den = xx + (v * v).sum(-1, True)
    return scale * ((xx * v - 0.5 * xh * u) / torch.where(den > 0, den, 1.0))


class GraphUpdate(nn.Module):
    """One shared tensor stores local, edge, and two-hop weights without factorization.
    The two tied candidates exchange the previous force and previous actual motion.
    """

    def __init__(self, swap=True, *, device=None, dtype=None):
        super().__init__()
        self.swap = swap
        self.weight = nn.Parameter(torch.empty((5, 3), device=device, dtype=dtype))
        with torch.no_grad():
            self.weight[0].uniform_(1 / 16, 5 / 48)
            self.weight[1:].uniform_(-1 / 96, 1 / 96)

    @torch.no_grad()
    def project_(self):
        self.weight[0].clamp_(1 / 16, 5 / 48)
        self.weight[1:].clamp_(-1 / 96, 1 / 96)

    def initial_history(self, x):
        return x.new_zeros((*x.shape[:-1], 6))

    @torch.no_grad()
    def commit(self, history, gradient, applied, accepted, pinned, reset=None):
        fixed = pinned.reshape(-1, gradient.shape[1], 1)
        new = torch.cat((-gradient, applied), -1).masked_fill(fixed, 0.0)
        updated = torch.where(accepted[:, None, None], new, history)
        return (
            updated if reset is None else updated.masked_fill(reset[:, None, None], 0.0)
        )

    def design(self, *, gradient, history, q, graph, root, pinned):
        batch, n, _ = gradient.shape
        fixed = pinned.reshape(-1, n, 1)
        k = q.sum(-1, True).masked_fill(fixed, 1.0)
        r = k.sqrt()
        f = (q / k).masked_fill(fixed, 0.0)
        x = -gradient.masked_fill(fixed, 0.0) / r
        past, step = history.detach().masked_fill(fixed, 0.0).split(3, -1)
        h, s = past / r, step * r
        if self.swap:
            h, s = s, h

        def channels(signal):
            return (f.unsqueeze(-1) * signal.unsqueeze(-2)).flatten(-2)

        def propagate(values):
            # sqrt(degree) * mean(values / sqrt(degree)) implements D^-1/2 A D^-1/2.
            t = values.flatten(0, 1) / root
            return (
                (graph.neighbor_mean(t) * root).view_as(values).masked_fill(fixed, 0.0)
            )

        first = propagate(
            torch.cat(
                (channels((x + fuse(x, h)) / 2), channels((x + fuse(x, s)) / 2)), -1
            )
        )
        one, two = first.split(9, -1)
        edge = (f.unsqueeze(-1) * one.unsqueeze(-2)).reshape(batch, n, 9, 3)
        return torch.cat(
            (
                channels(x).unflatten(-1, (3, 3)),
                edge,
                propagate(two).unflatten(-1, (3, 3)),
            ),
            2,
        ), r

    def forward(self, *, gradient, history, q, graph, root, pinned, trace=False):
        design, root_k = self.design(
            gradient=gradient,
            history=history,
            q=q,
            graph=graph,
            root=root,
            pinned=pinned,
        )
        view = self.weight[None].expand(gradient.shape[0], -1, -1)
        move = (design * view.reshape(len(view), 1, 15, 1)).sum(2) / root_k
        return (move, (view,)) if trace else move
