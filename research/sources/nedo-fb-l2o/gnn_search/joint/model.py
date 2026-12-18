"""One possible bounded graph update. Reference source, no training or runtime probes.
The scalar channels are tensor products of linear spline functions, with at most
four nonzero products per edge and four per vertex. The learned spatial and
temporal tables are shared over the graph. No learned unobservable factorization.
"""

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class Design:
    spatial: int
    temporal: int
    hops: int = 1
    domain: str = "base"
    history: str = "local"
    reduction: str = "edge"
    axes: str = "joint"
    signed: bool = True
    # max absolute table slope per input, in units of 1/denominator
    denominator: int = 64


def ratio(a, u):
    b = torch.linalg.vector_norm(u, dim=-1)
    c = b + torch.linalg.vector_norm(a, dim=-1)
    return b / torch.where(c > 0, c, 1.0)


def axis(t, n, separation=False):
    # knots from 1/3 to 2/3. Only the dimensionless interpolation argument is
    # extended constantly. Signed force and displacement are never clipped.
    v = (((4 * t - 2) if separation else (3 * t - 1)) * (n - 1)).clamp(0, n - 1)
    j = v.long().clamp_max(n - 2)
    return j, v - j


def interpolate(w, first, second, separation=False):
    i, t = axis(first, w.shape[1])
    j, r = axis(second, w.shape[2], separation)
    row0 = torch.lerp(w[:, i, j], w[:, i + 1, j], t)
    row1 = torch.lerp(w[:, i, j + 1], w[:, i + 1, j + 1], t)
    return torch.lerp(row0, row1, r).movedim(0, -1)


def fuse(a, u):
    # Same rational map as Frobenius.fuse. Scale cancels in exact arithmetic.
    peak = torch.maximum(a.abs().amax(-1, True), u.abs().amax(-1, True))
    peak = torch.where(peak > 0, peak, 1.0).detach()
    x, h = a / peak, u / peak
    X = x.square().sum(-1, True)
    den = X + h.square().sum(-1, True)
    return peak * (
        (X * h - 0.5 * (x * h).sum(-1, True) * x) / torch.where(den > 0, den, 1.0)
    )


class GraphUpdate(nn.Module):
    """One-hop edge messages, then one local readout. No global state.
    Parameters themselves, not their normalized images, are the table entries.
    This standalone reference must receive an undirected free-vertex graph.
    """

    def __init__(self, plan: Design):
        super().__init__()
        if (
            min(plan.spatial, plan.temporal) < 2
            or plan.hops != 1
            or plan.domain not in ("base", "wide")
            or plan.denominator < 64
            or (plan.reduction == "vertex" and plan.history != "local")
            or plan.history not in ("local", "sender", "both")
            or plan.reduction not in ("edge", "vertex")
            or plan.axes not in ("joint", "length", "angle")
        ):
            raise ValueError("outside the symbolic family")
        self.plan = plan
        self.A = nn.Parameter(torch.zeros(2, plan.spatial, plan.spatial))
        self.B = nn.Parameter(torch.zeros(2, plan.temporal, plan.temporal))
        self.direct = nn.Parameter(torch.zeros(1))

    def initial_history(self, x):
        return x.new_zeros(*x.shape[:-1], 6)

    @torch.no_grad()
    def commit(self, history, gradient, applied, accepted, pinned, reset=None):
        fresh = torch.cat((-gradient, applied), -1).masked_fill(
            pinned.reshape(-1, gradient.size(1), 1), 0.0
        )
        h = torch.where(accepted[:, None, None], fresh, history)
        return h if reset is None else h.masked_fill(reset[:, None, None], 0.0)

    @torch.no_grad()
    def admissible(self):
        """Pure predicate. Never remap arbitrary proposals to a common hidden scale."""
        c = 1 + self.direct.reshape(())
        wide = self.plan.domain == "wide"
        cap = c.clamp_max(1.0) if wide else 1.0
        tests = [
            c >= (1 / 4 if wide else 3 / 4),
            c <= 5 / 4,
            self.A.abs().amax() <= cap / 32,
            self.B.abs().amax() <= cap / 32,
        ]
        for w in [self.A, self.B]:
            for dim in (1, 2):
                tests.append(
                    w.diff(dim=dim).abs().amax()
                    * (
                        (w.shape[dim] - 1)
                        * (4 if w is self.A and dim == 2 else 3)
                        * self.plan.denominator
                    )
                    <= cap
                )
        return torch.stack(tests).all()

    def forward(self, *, gradient, q, history, pinned, edges):
        # edges is a list of undirected edges, once each, common across the batch.
        fixed = pinned.reshape(-1, gradient.size(1), 1)
        rootk = q.sum(-1, True).masked_fill(fixed, 1.0).sqrt()
        x = -gradient.masked_fill(fixed, 0.0) / rootk
        h, s = history.detach().masked_fill(fixed, 0.0).chunk(2, -1)
        h, s = h / rootk, s * rootk
        i, j = edges
        dst, src = torch.cat((i, j)), torch.cat((j, i))

        def mean(msg):
            deg = torch.bincount(dst, minlength=x.size(1)).clamp_min(1).to(x.dtype)
            return torch.zeros_like(x).index_add(1, dst, msg) / deg[None, :, None]

        if self.plan.reduction == "edge":
            a, u = x.index_select(1, src), x.index_select(1, dst)
        else:
            # Same one-hop budget. This control discards direction contrasts early.
            a, u = mean(x.index_select(1, src)), x

        def norm(w):
            return torch.linalg.vector_norm(w, dim=-1)

        denom = norm(a) + norm(u)
        denom = torch.where(denom > 0, denom, 1.0)
        t, z = norm(u) / denom, norm(a - u) / denom
        if self.plan.axes == "length":
            z = torch.zeros_like(z)
        if self.plan.axes == "angle":
            t = torch.zeros_like(t)
        A = interpolate(self.A, t, z, True)
        msg = A[..., 0:1] * a + A[..., 1:2] * fuse(a, u)
        B = interpolate(self.B, ratio(x, h), ratio(x, s))
        if self.plan.signed:
            past = B[..., 0:1] * fuse(x, h) + B[..., 1:2] * fuse(x, s)
        else:
            past = B[..., 0:1] * x + B[..., 1:2] * x
        # Both node observables are formed before the one graph exchange.
        if self.plan.reduction == "edge":
            if self.plan.history != "local":
                frac = 1.0 if self.plan.history == "sender" else 0.5
                msg = msg + frac * past.index_select(1, src)
                past = (1.0 - frac) * past
            msg = mean(msg)
        elif self.plan.history != "local":
            raise ValueError("Only local history in the pre-averaged control")
        out = (1 + self.direct) * x + msg + past
        return (out / rootk).masked_fill(fixed, 0.0)
