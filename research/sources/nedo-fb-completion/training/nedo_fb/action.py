"""One vector per vertex in observable local displacement units.
Inputs and history are detached. All biases and learned scale variables are absent.
"""

import torch
from torch import nn
from torch.nn import functional as F


def ratio(x, scale):
    return x / torch.where(scale > 0, scale, 1.0)


def length(x):
    return torch.linalg.vector_norm(x, dim=-1, keepdim=True)


def local_units(metadata, k_contact):
    # [ms, grams, MPa, mm] -> [N/m] for each contribution.
    t, m, E, h = metadata.unbind(-1)
    return torch.stack((1e3 * m / t.square(), 1e3 * E * h, k_contact), dim=-1)


class ActionGNN(nn.Module):
    taps = 4

    def __init__(self, width=96, anchored=False):
        super().__init__()
        # Node input: current force in local length units, its norm,
        # four secants, three shares of stiffness. One graph gather.
        dim = 4 + self.taps * 6 + 3
        self.hidden = nn.ModuleList(
            [
                nn.Linear(2 * dim, width, bias=False),
                nn.Linear(width, width, bias=False),
                nn.Linear(width, 4 * width, bias=False),
                nn.Linear(4 * width, width, bias=False),
            ]
        )
        self.out = nn.Linear(width, 3, bias=False)
        self.anchored = anchored
        if anchored:
            nn.init.zeros_(self.out.weight)
        self.ablation = ""
        self.project_()

    @torch.no_grad()
    def project_(self):
        # One constraint per hidden neuron at training time only. The physical
        # output matrix remains entirely free. No chained norm products.
        for m in self.hidden:
            m.weight.copy_(ratio(m.weight, length(m.weight)))

    @torch.no_grad()
    def bounds(self):
        return torch.stack(
            [length(m.weight).amax() for m in self.hidden]
        ).amax(), self.out.weight.norm()

    def initial_history(self, x):
        return x.new_zeros((*x.shape[:-1], self.taps * 6))

    @torch.no_grad()
    def commit(self, history, gradient, applied, accepted, pinned, reset=None):
        fixed = pinned.reshape(-1, gradient.size(1), 1)
        new = torch.cat(
            [
                gradient.masked_fill(fixed, 0),
                applied.masked_fill(fixed, 0),
                history[..., :-6],
            ],
            dim=-1,
        )
        h = torch.where(accepted[:, None, None], new, history)
        return h if reset is None else h.masked_fill(reset[:, None, None], 0)

    def features(self, g, h, q, graph, fixed):
        k = q.sum(-1, keepdim=True)
        p = g.masked_fill(fixed, 0) / k
        mag = length(p)
        old_g, old_d = h.unflatten(-1, (self.taps, 6)).split(3, -1)
        # Each secant uses adjacent records from the same timestep. Padding
        # contains (0,0); zero displacement has no curvature information.
        y = (
            torch.cat((g.unsqueeze(-2), old_g[..., :-1, :]), -2) - old_g
        ) / k.unsqueeze(-2)
        if getattr(self, "direct_pairs", False):
            # The records contain actual y at the time of the transition.
            y = old_g / k.unsqueeze(-2)
        sec = torch.cat([y, old_d], -1).masked_fill(
            (old_d == 0).all(-1, keepdim=True), 0
        )
        shared = getattr(self, "shared_reference", False)
        sec = (sec if shared else ratio(sec, length(sec) + mag.unsqueeze(-2))).flatten(
            -2
        )
        if self.ablation == "permute":
            # Keep all 4 local secants together and preserve the sample histogram.
            sec = torch.roll(sec, shifts=sec.size(1) // 2, dims=1)
        pack = torch.cat([p, mag, sec, q / k], -1).masked_fill(fixed, 0)
        neighbors = graph.neighbor_mean(pack.flatten(0, 1)).view_as(pack)
        unit = mag + neighbors[..., 3:4]
        if shared:
            # All 4 records, the current gradient and their one-hop means use
            # the SAME denominator in metres. K shares are already unitless.
            local = length(pack[..., 4:28].unflatten(-1, (self.taps, 6))).amax(-2)
            nearby = length(neighbors[..., 4:28].unflatten(-1, (self.taps, 6))).amax(-2)
            unit_in = torch.maximum(unit, torch.maximum(local, nearby))

            def normalized(a):
                return torch.cat([ratio(a[..., :28], unit_in), a[..., 28:]], -1)

            pack, neighbors = normalized(pack), normalized(neighbors)
            feat = torch.cat(
                (pack[..., :4], neighbors[..., :4], pack[..., 4:], neighbors[..., 4:]),
                -1,
            )
            return feat, unit.masked_fill(fixed, 0)
        feat = torch.cat(
            (
                ratio(pack[..., :4], unit),
                ratio(neighbors[..., :4], unit),
                pack[..., 4:],
                neighbors[..., 4:],
            ),
            dim=-1,
        )
        return feat, unit.masked_fill(fixed, 0)

    def forward(self, *, gradient, history, q, graph, root, pinned, trace=False):
        fixed = pinned.reshape(-1, gradient.shape[1], 1)
        if self.ablation == "no_history":
            history = torch.zeros_like(history)
        x, a = self.features(
            gradient.detach(), history.detach(), q.detach(), graph, fixed
        )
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
        d = a * op(z, 4)
        if self.anchored:
            # A fixed damped descent step for a diagonal local metric.
            # The learned vector can change any component including reversing it.
            d = d - 0.25 * gradient.detach().masked_fill(fixed, 0) / q.detach().sum(
                -1, keepdim=True
            )
        return (d, views) if trace else d


class VectorAction(ActionGNN):
    """Coordinate changes act on vector channels only. Scalar features and the
    nonlinear core see lengths and local physical ratios in the same units as
    the direct network. Each hidden vector is shared across spatial axes."""

    def __init__(self, width=96):
        nn.Module.__init__(self)
        self.anchored = False
        self.ablation = ""
        self.hidden = nn.ModuleList(
            [
                nn.Linear(18, width, bias=False),
                nn.Linear(width + 8, width, bias=False),
                nn.Linear(width, 4 * width, bias=False),
                nn.Linear(4 * width, width, bias=False),
            ]
        )
        self.out = nn.Linear(width, 1, bias=False)
        self.project_()

    def forward(self, *, gradient, history, q, graph, root, pinned, trace=False):
        fixed = pinned.reshape(-1, gradient.shape[1], 1)
        if self.ablation == "no_history":
            history = torch.zeros_like(history)
        x, a = self.features(
            gradient.detach(), history.detach(), q.detach(), graph, fixed
        )
        views = (
            tuple(p[None].expand(len(x), *p.shape) for p in self.parameters())
            if trace
            else None
        )

        def op(v, i):
            if views is not None:
                return torch.bmm(v, views[i].mT)
            return (self.hidden[i] if i < 4 else self.out)(v)

        vec = torch.cat((x[..., :3], x[..., 4:7], x[..., 8:32], x[..., 35:59]), -1)
        vec = vec.unflatten(-1, (18, 3)).transpose(-2, -1).flatten(1, 2)
        scal = torch.cat((x[..., 3:4], x[..., 7:8], x[..., 32:35], x[..., 59:62]), -1)
        v = op(vec, 0).unflatten(1, (x.size(1), 3))
        norms = torch.linalg.vector_norm(v, dim=2)
        z = op(torch.cat((norms, scal), -1), 1)
        z = z + op(F.leaky_relu(op(z, 2), 0.1), 3)
        d = a * op((v * z.unsqueeze(2)).flatten(1, 2), 4).view_as(gradient)
        return (d, views) if trace else d


class SharedAction(ActionGNN):
    shared_reference = True


class SharedVector(VectorAction):
    shared_reference = True
