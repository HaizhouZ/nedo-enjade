"""All-neural one-hop optimizer. A reference implementation, no solver calls.

Each batch bucket shares a free-vertex graph. The final vector contraction is
ordered so that no [batch,edge,width,3] activation needs to be materialized.
The two scalar layers and the vector lift are learned jointly.
"""

from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn


class Graph(NamedTuple):
    dst: torch.Tensor
    src: torch.Tensor
    count: torch.Tensor


class Memory(NamedTuple):
    gradient: torch.Tensor
    displacement: torch.Tensor


def graph_for(edges, vertices):
    """One copy of each undirected edge. Isolated vertices get a self-edge."""
    i, j = edges
    deg = torch.bincount(torch.cat((i, j)), minlength=vertices)
    lone = torch.where(deg == 0)[0]
    return Graph(torch.cat((i, j, lone)), torch.cat((j, i, lone)), deg.clamp_min(1))


def gram3(z):
    """Six independent entries of a three-vector Gram matrix."""
    x, h, s = z.unbind(-2)
    return torch.stack(
        (
            (x * x).sum(-1),
            (x * h).sum(-1),
            (x * s).sum(-1),
            (h * h).sum(-1),
            (h * s).sum(-1),
            (s * s).sum(-1),
        ),
        -1,
    )


class NeuralUpdate(nn.Module):
    """g in N, applied step in m, physical fields in N/m. All outputs in m.
    force_unit and length_unit set coordinates, not a predicted step.
    q = [inertia, elasticity, contact] from existing observation metadata.
    """

    def __init__(self, hidden=384, channels=296, force_unit=0.1, length_unit=1e-4):
        super().__init__()
        if min(force_unit, length_unit) <= 0:
            raise ValueError("units must be positive")
        self.force_unit = force_unit
        self.length_unit = length_unit
        self.encode = nn.Linear(18, hidden)
        self.mix = nn.Linear(hidden, channels, bias=False)
        self.edge = nn.Linear(19, channels)
        self.vector = nn.Linear(6, channels, bias=False)

    @staticmethod
    def initial_history(gradient):
        return Memory(torch.zeros_like(gradient), torch.zeros_like(gradient))

    @staticmethod
    @torch.no_grad()
    def commit(history, gradient, applied, accepted, pinned, reset):
        """Only accepted observations are written. A new frame clears both slots."""
        clear = reset.reshape(-1, 1, 1) | pinned.reshape(-1, gradient.size(1), 1)
        take = accepted.reshape(-1, 1, 1)
        return Memory(
            torch.where(take, gradient, history.gradient).masked_fill(clear, 0),
            torch.where(take, applied, history.displacement).masked_fill(clear, 0),
        )

    def forward(self, *, gradient, q, history, pinned, graph):
        dst, src, degree = graph
        mask = pinned.reshape(-1, gradient.size(1), 1)
        signals = torch.stack(
            (
                gradient / self.force_unit,
                history.gradient.detach() / self.force_unit,
                history.displacement.detach() / self.length_unit,
            ),
            dim=-2,
        )
        signals = signals.masked_fill(mask.unsqueeze(-1), 0.0)
        material = (q * (self.length_unit / self.force_unit)).masked_fill(mask, 0.0)
        # Topology is read only here. Everything after this is local to dst.
        packet = torch.cat((signals.flatten(-2), material), -1)
        left = packet.index_select(1, dst)
        right = packet.index_select(1, src)
        xi = left[..., :9].unflatten(-1, (3, 3))
        xj = right[..., :9].unflatten(-1, (3, 3))
        shape = (gradient.size(0), gradient.size(1))
        inv_degree = degree.to(gradient.dtype).reciprocal()[None, :, None]

        def pool(values):
            return (
                values.new_zeros(*shape, values.size(-1)).index_add(1, dst, values)
                * inv_degree
            )

        # Neighborhood max-pooling. The reference is shared across all
        # incoming edges. The exact-zero branch has no fixed epsilon.
        lengths = torch.maximum(
            torch.linalg.vector_norm(xi, dim=-1), torch.linalg.vector_norm(xj, dim=-1)
        )
        amps = torch.stack((lengths[..., 0], lengths.amax(-1)), -1)
        peaks = amps.new_zeros(*shape, 2).scatter_reduce(
            1,
            dst[None, :, None].expand_as(amps),
            amps,
            reduce="amax",
            include_self=True,
        )
        current, scale = peaks.split(1, -1)
        denom = torch.where(scale > 0, scale, 1.0).index_select(1, dst).unsqueeze(-1)
        a, b = xi / denom, xj / denom
        features = torch.cat((gram3(a), gram3(b), left[..., 9:], right[..., 9:]), -1)
        alignment = (a[..., 0, :] * b[..., 0, :]).sum(-1, keepdim=True)
        # The same incoming packet feeds both linear maps. mix runs once
        # per RECEIVER. Repeating its result at dst never visits src again.
        hidden = pool(F.silu(self.encode(features)))
        context = self.mix(hidden).index_select(1, dst)
        act = F.silu(context + self.edge(torch.cat((features, alignment), -1)))
        # Algebraically sum_c act_c * vector([a;b])_c. A second learned
        # readout scale here would introduce an exact compensating rescale.
        weights = F.linear(act, self.vector.weight.T)
        messages = (weights.unsqueeze(-1) * torch.cat((a, b), -2)).sum(-2)
        return (self.length_unit * current * pool(messages)).masked_fill(mask, 0.0)
