"""Factorial ablations of a shared, one-output graph optimizer.
Global context comes from the current signed gradient only. Temporal attention
uses a causal window of the four committed pairs and the present gradient.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .gain import (
    MultiplicativeGNN,
    graph_inputs,
    graph_transpose,
    local_unit,
    norm_bound,
)


class Variant(MultiplicativeGNN):
    def __init__(self, variant):
        super().__init__()
        self.has_global = variant in ("global", "both")
        self.has_time = variant in ("temporal", "both")
        # Instantiate in the same order for all variants for matched seeds.
        g = nn.Linear(7, 96, bias=False)
        if self.has_global:
            self.pool_proj = g
        if self.has_time:
            self.qkv = nn.Linear(14, 48, bias=False)
            self.attn_out = nn.Linear(16, 96, bias=False)
            self.lag = nn.Parameter(torch.zeros(1, 2, 5))
        self.project_()

    @torch.no_grad()
    def bounds(self):
        w, rate = super().bounds()
        if not getattr(self, "has_time", False):
            return w, rate
        # Each 5x14 token matrix has Frobenius norm <= 1. Softmax has
        # Lipschitz constant <= 1/2. Position biases are input-independent.
        q, k, v = [norm_bound(p) for p in self.qkv.weight.chunk(3, 0)]
        attn = norm_bound(self.attn_out.weight) * v * (1 + q * k / math.sqrt(8))
        post = (
            (1 - self.floor)
            * 0.25
            * norm_bound(self.response.weight)
            * (1 + norm_bound(self.expand.weight) * norm_bound(self.reduce.weight))
        )
        return w, rate + math.sqrt(1.5) * w.square() * post * attn

    def vector(self, f, history, q, graph, root, pinned, views=None, diagnostics=False):
        fixed = pinned.reshape(-1, f.shape[1], 1)
        drive, shape = graph_inputs(f, history, q, graph, root, fixed)
        ps = (
            dict(zip((n for n, _ in self.named_parameters()), views))
            if views is not None
            else dict(self.named_parameters())
        )

        def affine(name, x):
            w = ps[name + ".weight"]
            b = ps.get(name + ".bias")
            if views is None:
                return F.linear(x, w, b)
            out = torch.bmm(x, w.mT)
            return out if b is None else out + b[:, None, :]

        z = affine("carrier", drive)
        a = affine("stem", shape)
        if self.has_global:
            # One per mesh, no reduction across samples. Local path stays intact.
            cur = f.masked_fill(fixed, 0.0)
            pooled = torch.cat(
                (cur, cur.abs(), torch.linalg.vector_norm(cur, dim=-1, keepdim=True)),
                -1,
            ).mean(1, keepdim=True)
            a = a + affine("pool_proj", local_unit(pooled))
        h = affine("mix", F.leaky_relu(a, 0.1))
        if self.has_time:
            b, n = f.shape[:2]
            own, nb, mag = shape[..., :63].split([27, 27, 9], dim=-1)
            # One token for now (no current displacement), then k-1 to k-4.
            vec = torch.cat(
                (
                    own.unflatten(-1, (9, 3)),
                    nb.unflatten(-1, (9, 3)),
                    mag.unsqueeze(-1),
                ),
                -1,
            )
            tokens = torch.cat(
                (vec[:, :, :1], torch.zeros_like(vec[:, :, :1]), vec[:, :, 1:]), 2
            ).reshape(b, n * 5, 14)
            qkv = affine("qkv", tokens).view(b, n, 5, 3, 2, 8)
            query = qkv[:, :, 0, 0]
            key = qkv[:, :, :, 1]
            value = qkv[:, :, :, 2]
            bias = ps["lag"].transpose(-1, -2)
            scores = (key * query.unsqueeze(2)).sum(-1) * (1 / math.sqrt(8)) + bias
            weights = torch.softmax(scores, dim=2)
            ctx = (value * weights.unsqueeze(-1)).sum(2).reshape(b, n, 16)
            h = h + affine("attn_out", ctx)
        h = h + affine("reduce", F.leaky_relu(affine("expand", h), 0.1))
        gain = self.floor + (1 - self.floor) * torch.sigmoid(affine("response", h))
        w = ps["carrier.weight"]
        y = (gain * z) @ w if views is None else torch.bmm(gain * z, w)
        u = -graph_transpose(y, graph, root, fixed)
        return (u, gain, z) if diagnostics else u
