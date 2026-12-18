"""Multiplicative NeDO-FB graph update. All inference operations are local.

graph.neighbor_mean(flat) works on disjoint, undirected samples in [batch*N,C].
root = sqrt(max(degree,1)) in [batch*N,1]. Prefix dims of vectors are [batch,N].
The two fixed input units are part of the model, not live sample statistics.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


def node_context(metadata):
    """Static [dt_ms, mass_g, E_MPa, thickness_mm]. Cache whenever geometry changes."""
    if metadata.shape[-1] != 4:
        raise ValueError("expected [dt_ms,mass_g,E_MPa,thickness_mm]")
    units = metadata.new_tensor([1000 / 300, 1.0, 1.0, 1.0])
    x = torch.cat((torch.ones_like(metadata[..., :1]), metadata / units), -1)
    return x / torch.linalg.vector_norm(x, dim=-1, keepdim=True)


def local_unit(x):
    # Scale before norm for FP32. Do not use a fixed epsilon: exact zero has its own case.
    peak = x.abs().amax(-1, keepdim=True)
    y = x / torch.where(peak > 0, peak, 1.0)
    length = torch.linalg.vector_norm(y, dim=-1, keepdim=True)
    return y / torch.where(length > 0, length, 1.0)


def symmetric(x, graph, root, fixed):
    """S = P D^(-1/2) Adj D^(-1/2) P, where P masks pinned vertices."""
    flat = x.masked_fill(fixed, 0.0).flatten(0, 1)
    return (graph.neighbor_mean(flat / root) * root).view_as(x).masked_fill(fixed, 0.0)


def graph_inputs(f, history, q, graph, root, fixed):
    """Single gather of C=36 for 4 taps. Return 6 absolute and 68 relative channels."""
    f = f.masked_fill(fixed, 0.0)
    taps = history.shape[-1] // 6
    # Each history record is [previous force, actual accepted displacement].
    buf = torch.cat((f, history.masked_fill(fixed, 0.0) / math.sqrt(taps)), -1)
    v = buf.unflatten(-1, (-1, 3))
    mag = torch.linalg.vector_norm(v, dim=-1)
    nb = symmetric(torch.cat((buf, mag), -1), graph, root, fixed)
    drive = torch.cat((f, nb[..., :3]), -1) * math.sqrt(0.5)
    shape = local_unit(torch.cat((buf, nb), -1))
    return drive, torch.cat((shape, q), -1)


def graph_transpose(y, graph, root, fixed):
    a, b = y.split(3, -1)
    return ((a + symmetric(b, graph, root, fixed)) * math.sqrt(0.5)).masked_fill(
        fixed, 0.0
    )


def norm_bound(w):
    """Training only. Bound ||w||_2 by sqrt(max row sum of the smaller Gram)."""
    gram = w.T @ w if w.shape[0] >= w.shape[1] else w @ w.T
    return gram.abs().sum(-1).amax().sqrt()


class MultiplicativeGNN(nn.Module):
    force_unit_N = 0.1
    step_unit_m = 1e-4
    floor = 1.0e-3

    def __init__(self, width=96, taps=4, cap=1.0, rho=0.75):
        super().__init__()
        if (
            width < 6
            or taps < 1
            or not (math.isfinite(cap) and cap > 0 and 0 < rho < 1)
        ):
            raise ValueError("invalid dimensions or bounds")
        self.taps = taps
        self.cap = float(cap)
        self.rho = float(rho)
        self.dynamic = 7 * (1 + 2 * taps)
        self.carrier = nn.Linear(6, width, bias=False)
        self.stem = nn.Linear(self.dynamic + 5, width)
        self.mix = nn.Linear(width, width)
        self.expand = nn.Linear(width, 4 * width)
        self.reduce = nn.Linear(4 * width, width)
        self.response = nn.Linear(width, width)
        with torch.no_grad():
            self.carrier.weight.normal_(std=0.12 / math.sqrt(width))
            self.response.bias.zero_()
        self.project_()

    def initial_history(self, x):
        return x.new_zeros((*x.shape[:-1], self.taps * 6))

    @torch.no_grad()
    def commit(self, history, gradient, applied, accepted, pinned, reset=None):
        """Use after acceptance. Reset wins on a frame boundary or sample replacement."""
        fixed = pinned.reshape(-1, gradient.shape[1], 1)
        pair = torch.cat((gradient / self.force_unit_N, applied / self.step_unit_m), -1)
        new = torch.cat((pair.masked_fill(fixed, 0.0), history[..., :-6]), -1)
        h = torch.where(accepted[:, None, None], new, history)
        return h if reset is None else h.masked_fill(reset[:, None, None], 0.0)

    @torch.no_grad()
    def bounds(self):
        w, stem, mix, expand, reduce, response = (
            norm_bound(a)
            for a in (
                self.carrier.weight,
                self.stem.weight[:, : self.dynamic],
                self.mix.weight,
                self.expand.weight,
                self.reduce.weight,
                self.response.weight,
            )
        )
        lip = (1 - self.floor) * 0.25 * response * (1 + reduce * expand) * mix * stem
        return w, w.square() * lip * math.sqrt(1.5)

    @torch.no_grad()
    def project_(self):
        """Use once after every shared optimizer step. FP32 / IEEE, outside autocast."""
        # No per-step division by a learned output or by the acceptance fraction.
        w, history_bound = self.bounds()
        margin = 1 - 128 * torch.finfo(w.dtype).eps
        limit = self.cap * margin
        wc = limit / w.clamp_min(limit)
        self.carrier.weight.mul_(wc)
        limit = self.rho * margin
        self.response.weight.mul_(
            limit / (history_bound * wc.square()).clamp_min(limit)
        )

    def parts(self):
        """Order matches trace views and balanced_vjp, including shared carrier."""
        return tuple(self.parameters())

    def vector(self, f, history, q, graph, root, pinned, views=None, diagnostics=False):
        """Dimensionless forward. Full parameter derivatives include both uses of W."""
        fixed = pinned.reshape(-1, f.shape[1], 1)
        drive, shape = graph_inputs(f, history, q, graph, root, fixed)
        # Use ordinary linear on inference; views give exact per-example VJPs.
        if views is None:
            z = self.carrier(drive)
            h = self.mix(F.leaky_relu(self.stem(shape), 0.1))
            h = h + self.reduce(F.leaky_relu(self.expand(h), 0.1))
            logits = self.response(h)
        else:
            w, *p = views

            def affine(x, i):
                return torch.bmm(x, p[2 * i].mT) + p[2 * i + 1][:, None, :]

            z = torch.bmm(drive, w.mT)
            h = affine(F.leaky_relu(affine(shape, 0), 0.1), 1)
            h = h + affine(F.leaky_relu(affine(h, 2), 0.1), 3)
            logits = affine(h, 4)
        gain = self.floor + (1 - self.floor) * torch.sigmoid(logits)
        y = (
            (gain * z) @ self.carrier.weight
            if views is None
            else torch.bmm(gain * z, w)
        )
        u = -graph_transpose(y, graph, root, fixed)
        return (u, gain, z) if diagnostics else u

    def forward(self, *, gradient, history, q, graph, root, pinned, trace=False):
        views = None
        if trace:
            views = tuple(p[None].expand(len(gradient), *p.shape) for p in self.parts())
        u = self.vector(
            gradient.detach() / self.force_unit_N,
            history.detach(),
            q.detach(),
            graph,
            root,
            pinned,
            views=views,
        )
        d = u * self.step_unit_m
        return (d, views) if trace else d


def balanced_vjp(d, views, seed, reduction="unit"):
    """Sum per-example parameter gradients with the selected weighting. Apply a single batch divisor downstream.
    Supply finite inputs and the unnormalized physical dL/dd. Mask invalid samples
    with zero seed and skip the optimizer on any nonfinite VJP.
    """
    grads = torch.autograd.grad(d, views, seed.detach())
    raw = torch.cat([g.flatten(1) for g in grads], 1)
    unit = local_unit(raw) if reduction == "unit" else raw
    split = unit.sum(0).split([p[0].numel() for p in views])
    return tuple(x.view_as(p[0]) for x, p in zip(split, views)), raw, unit
