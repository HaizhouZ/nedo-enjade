"""Source for the retained one-exchange family. No solver or training imports.
All parameters are effective filter coefficients. The fresh-state flag is
explicit because a missing prior force need not have been a measured zero.
"""

import torch
from torch import nn


def div(a, b):
    return a / torch.where(b > 0, b, 1.0)


def norm(x):
    return torch.linalg.vector_norm(x, dim=-1, keepdim=True)


def dot(x, y):
    return (x * y).sum(dim=-1, keepdim=True)


def interval(t, n):
    pos = t.squeeze(-1).clamp(0, 1) * (n - 1)
    i = pos.long().clamp_max(n - 2)
    return i, pos - i


def table(coeff, t, z):
    # Two independent filters, shared on every graph. Only four active knots.
    i, a = interval(t, coeff.shape[-2])
    j, b = interval(z, coeff.shape[-1])
    v0 = torch.lerp(coeff[:, i, j], coeff[:, i + 1, j], a)
    v1 = torch.lerp(coeff[:, i, j + 1], coeff[:, i + 1, j + 1], a)
    return torch.lerp(v0, v1, b).movedim(0, -1)


def lateral(x, h):
    # Exact O(3)-covariant signed vector, perpendicular to x. The rescaling
    # cancels algebraically. At the joint origin the chosen value is zero.
    peak = torch.maximum(x.abs().amax(-1, True), h.abs().amax(-1, True)).detach()
    a, b = div(x, peak), div(h, peak)
    return peak * div(dot(a, a) * b - dot(a, b) * a, dot(a, a) + dot(b, b))


class ResponseGNN(nn.Module):
    """gradient is -b. q contains inertia, material and contact in common units.
    One undirected graph per batch bucket. Edges list each free pair once,
    without loops. Isolated vertices are treated as their own neighbors.
    """

    def __init__(self, spatial=240, history=32, material=9):
        super().__init__()
        if min(spatial, history) < 2 or material < 3 or material % 2 != 1:
            raise ValueError("odd material count and nontrivial axes required")
        self.A = nn.Parameter(torch.ones(2, spatial, spatial))
        # Material intercept at the middle knot is fixed to zero and absent.
        self.g = nn.Parameter(torch.zeros(2, material - 1))
        self.B = nn.Parameter(torch.ones(2, material))
        self.C = nn.Parameter(torch.ones(2, material))
        self.E = nn.Parameter(torch.zeros(2, material))
        self.H = nn.Parameter(torch.zeros(2, history, history))

    def offsets(self):
        l, r = self.g.chunk(2, dim=1)
        return torch.cat((l, l.new_zeros(2, 1), r), dim=1)

    @torch.no_grad()
    def admissible(self):
        # Predicate only. No clipping, projection, weight renormalization or
        # lower bound on the displacement. No trainable zero-anchor slot.
        return (
            (self.A.amin((1, 2)) + self.offsets().amin(1) > 0).all()
            & (self.B >= 0).all()
            & (self.C >= self.E.abs()).all()
            & torch.stack([v.isfinite().all() for v in self.parameters()]).all()
        )

    @torch.no_grad()
    def response_margin(self):
        """Optional certificate in encoded coordinates, never applied to d.
        A positive result certifies fixed-history strong monotonicity under
        the assumptions in REVIEW.md. A nonpositive result is inconclusive.
        """

        def slope(w, inv_span2):
            return torch.maximum(
                w.diff(dim=1).abs().amax() * 3 * (w.size(1) - 1),
                w.diff(dim=2).abs().amax() * inv_span2 * (w.size(2) - 1),
            )

        L = torch.maximum(
            self.A.diff(dim=1).abs().amax() * 6 * (self.A.size(1) - 1),
            self.A.diff(dim=2).abs().amax() * 4 * (self.A.size(2) - 1),
        )
        base = self.A[:, -1, 0:1]
        a = base + self.offsets()
        amp = (self.A - base[:, :, None]).abs().amax((1, 2), keepdim=False)[:, None]
        M = torch.maximum(
            amp, torch.maximum((self.B - a).abs(), (self.C - a).abs() + self.E.abs())
        )
        return (
            (a.amin(0) - 14 * M.amax(0)).amin()
            - 6 * L
            - 6 * self.H.abs().amax()
            - 2 * slope(self.H, 3)
        )

    @staticmethod
    def initial_history(gradient):
        return (
            torch.zeros_like(gradient),
            torch.zeros_like(gradient),
            torch.zeros_like(gradient[..., :1], dtype=torch.bool),
        )

    @staticmethod
    @torch.no_grad()
    def commit(history, gradient, applied, accepted, pinned, reset):
        old, step, valid = history
        clear = reset.reshape(-1, 1, 1) | pinned.reshape(-1, gradient.size(1), 1)
        take = accepted.reshape(-1, 1, 1)
        return (
            torch.where(take, -gradient, old).masked_fill(clear, 0),
            torch.where(take, applied, step).masked_fill(clear, 0),
            (valid | take) & ~clear,
        )

    @staticmethod
    @torch.no_grad()
    def prepare_graph(edges, vertices, dtype):
        """Once per free topology. Symmetric edge weights and remaining self weight."""
        i, j = edges
        nodes = torch.arange(vertices, device=i.device)
        dst, src = torch.cat((i, j)), torch.cat((j, i))
        deg = torch.bincount(dst, minlength=vertices)
        w = torch.maximum(deg[dst], deg[src]).double().reciprocal()
        own = w.new_ones(vertices).index_add(0, dst, -w).clamp_min(0)
        return (
            torch.cat((dst, nodes)),
            torch.cat((src, nodes)),
            torch.cat((w, own)).to(dtype)[None, :, None],
        )

    def forward(self, *, gradient, q, history, pinned, graph):
        mask = pinned.reshape(-1, gradient.size(1), 1)
        K = q.sum(-1, True).masked_fill(mask, 1.0)
        k = K.sqrt()
        rho = (q[..., :1] / K).masked_fill(mask, 0.0)
        x = -gradient.masked_fill(mask, 0.0) / k
        old, step, valid = history
        use = valid & ~mask
        h = old.detach().masked_fill(~use, 0.0) / k
        s = step.detach().masked_fill(~use, 0.0) * k
        X, H, R = norm(x), norm(h), norm(s)
        F = norm(x - h).masked_fill(~use, 0.0)
        Xs = div(dot(x, s), torch.maximum(X, R))
        gate = table(self.H, 3 * div(H, X + H) - 1, 3 * div(R, X + R) - 1)
        side = gate[..., 0:1] * lateral(x, h) + gate[..., 1:2] * lateral(x, s)
        # A single communication. Physical and history measurements are all
        # formed on nodes before this point.
        dst, src, weight = graph

        def pair(v):
            return v.index_select(1, dst) + v.index_select(1, src)

        xi, xj = x.index_select(1, dst), x.index_select(1, src)
        S, f, r = pair(X), pair(F), pair(R)
        J = pair(Xs)
        t = div(torch.minimum(X.index_select(1, dst), X.index_select(1, src)), S)
        z = div(norm(xi - xj), S)
        A = table(self.A, 6 * t - 2, 4 * z - 2)
        m, u = interval(pair(rho) * 0.5, self.B.shape[-1])

        def physical(w):
            return torch.lerp(w[:, m], w[:, m + 1], u).movedim(0, -1)

        # Dimensionless shares are entirely observed. We never multiply two
        # learned filters, invert a Hessian, or run a step-size solver.
        total = S + f + r
        a = div(S, total) * (A + physical(self.offsets()))
        coeff = (
            a
            + div(f, total) * physical(self.B)
            + div(r, total) * physical(self.C)
            + div(J, total) * physical(self.E)
        )
        msg = 0.5 * (coeff[..., 0:1] * (xi + xj) + coeff[..., 1:2] * (xi - xj))
        agg = torch.zeros_like(x).index_add(1, dst, weight * msg)
        y = agg + side
        return (y / k).masked_fill(mask, 0.0)
