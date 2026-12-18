"""A one-pair inverse BFGS map with a GNN prior on unobserved curvature."""

import math
import torch
from torch import nn
from torch.nn import functional as F
from .action import ActionGNN


def dot(u, v):
    return (u * v).sum((1, 2), keepdim=True)


def local_apply(raw, k, t):
    """L L^T t/k, implemented as two products, no assembled matrix."""
    a, b, c = (F.softplus(raw[..., :3]) / math.log(2.0)).unbind(-1)
    p, q, r = raw[..., 3:].unbind(-1)
    x, y, z = t.unbind(-1)
    h, i, j = a * x + p * y + q * z, b * y + r * z, c * z
    return torch.stack((a * h, p * h + b * i, q * h + r * i + c * j), -1) / k


def apply(raw, k, s, y, v, scaling="guard"):
    """The same raw, s, y and k define an operator on arbitrary vectors v."""
    sy = dot(s, y)
    ss, yy = dot(k * s, s), dot(y / k, y)
    threshold = 1.0e-4 * ss.sqrt() * yy.sqrt()
    if scaling == "guard":
        threshold = torch.maximum(threshold, 0.2 * ss)
    valid = (sy > threshold) & torch.isfinite(sy)
    s = torch.where(valid, s, 0.0)
    y = torch.where(valid, y, 0.0)
    denom = torch.where(valid, sy, 1.0)
    a = dot(s, v) / denom
    u = local_apply(raw, k, v - a * y)
    if scaling == "bb":
        u = u * (denom / torch.where(valid, yy, 1.0))
    if scaling in ("cos", "guard"):
        u = u * (denom / torch.where(valid, ss.sqrt() * yy.sqrt(), 1.0)).square()
    return u + s * (a - dot(y, u) / denom), valid


class Completion(ActionGNN):
    direct_pairs = True

    def __init__(self, method="recovered", width=96):
        super().__init__(width)
        assert method in ("fixed", "recovered", "prior")
        self.method = method
        self.out = nn.Linear(width, 6, bias=False)
        nn.init.zeros_(self.out.weight)
        self.record = False
        self.scaling = "guard"

    def forward(self, *, gradient, history, q, graph, root, pinned, trace=False):
        fixed = pinned.reshape(-1, gradient.size(1), 1)
        g = gradient.detach().masked_fill(fixed, 0.0)
        k = q.detach().sum(-1, keepdim=True)
        h = history.detach().masked_fill(fixed, 0.0)
        if self.ablation == "no_history":
            h = torch.zeros_like(h)
        x, _ = self.features(g, h, q.detach(), graph, fixed)
        views = (
            tuple(p[None].expand(len(x), *p.shape) for p in self.parameters())
            if trace
            else None
        )

        def op(v, i):
            if views is not None:
                return torch.bmm(v, views[i].mT)
            return (self.hidden[i] if i < 4 else self.out)(v)

        z = op(F.leaky_relu(op(x, 0), 0.1), 1)
        z = z + op(F.leaky_relu(op(z, 2), 0.1), 3)
        raw = op(z, 4)
        y, s = h[..., :3], h[..., 3:6]
        if self.method == "prior" or self.ablation == "no_pair":
            s = torch.zeros_like(s)
        a, used = apply(raw, k, s, y, g, self.scaling)
        if self.record:
            self.snapshot = (raw, k, s, y, g, used)
        d = -0.5 * a.masked_fill(fixed, 0.0)
        return (d, views) if trace else d
