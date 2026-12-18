"""Local SO(3)/O(3) vector policy.  Inputs are detached within-frame observations.

The physical basis is diagonal on active free coordinates. There is one
effective 3-vector per vertex. No matrix or step-length head is learned.
"""

import math
import torch
from torch import nn
from torch.nn import functional as F


def ratio(x, r):
    return x / torch.where(r > 0, r, 1.0)


def length(x):
    return torch.linalg.vector_norm(x, dim=-1, keepdim=True)


def local_units(metadata, k_contact):
    # [ms, grams, MPa, mm] -> stiffness proxies [N/m].
    t, m, E, h = metadata.unbind(-1)
    return torch.stack((1.0e3 * m / t.square(), 1.0e3 * E * h, k_contact), dim=-1)


def response(g, h, k):
    # Independent local fits to the last four accepted within-frame transitions.
    # A missing record has (g_prev,s)=(0,0); it is never a measurement.
    grad, s = h.unflatten(-1, (4, 6)).split(3, -1)
    y = torch.cat((g.unsqueeze(-2), grad[..., :-1, :]), -2) - grad
    # A row with no displacement cannot establish an inverse response. Its
    # force is still observable in encode() and in the following difference.
    y = torch.where((s != 0).any(-1, keepdim=True), y, 0.0)
    sy = (s * y).sum((-2, -1)).unsqueeze(-1)
    yy = y.square().sum((-2, -1)).unsqueeze(-1)
    use = (sy > 0) & (yy > 0)
    # Positive least-squares fit, with a physical upper bound on compliance.
    prior = k.reciprocal()
    fit = sy / torch.where(use, yy, 1.0)
    return torch.where(use, torch.minimum(prior, fit), prior), use, use & (fit < prior)


def encode(g, h, q, graph, fixed, cold_only=False, stats=None):
    k = q.sum(-1, keepdim=True)
    tau, positive, observed = response(g, h, k)
    if stats is not None:
        with torch.no_grad():
            stats.copy_(
                torch.stack(
                    [positive.float().mean(), observed.float().mean(), (tau * k).mean()]
                )
            )
    if cold_only:
        tau = k.reciprocal()
    p = tau * g
    past_g, past_s = h.unflatten(-1, (4, 6)).split(3, -1)
    # Convert every force with the SAME current observed inverse response.
    old = torch.cat((past_g * tau.unsqueeze(-2), past_s), -1).flatten(-2)
    pack = torch.cat([p, length(p), old, q / k, tau * k], -1).masked_fill(fixed, 0)
    env = graph.neighbor_mean(pack.flatten(0, 1)).view_as(pack)
    a = pack[..., 3:4] + env[..., 3:4]
    hist = torch.cat((pack[..., 4:28], env[..., 4:28]), -1).unflatten(-1, (16, 3))
    scale = torch.maximum(a, length(hist).amax(-2))
    # A shared scale for every recorded vector. Current vectors / a and
    # a/scale let the policy recover the current vectors / scale as well.
    now = torch.stack((pack[..., :3], env[..., :3]), -2)
    vec = torch.cat((ratio(now, a.unsqueeze(-2)), ratio(hist, scale.unsqueeze(-2))), -2)
    scal = torch.cat(
        (
            ratio(pack[..., 3:4], a),
            ratio(a, scale),
            pack[..., 28:],
            env[..., 28:],
        ),
        -1,
    )
    return vec, scal, (0.5 * a).masked_fill(fixed, 0)


def synthesis(a, c):
    effective = torch.where(a > 0, c, 0.0)
    return a * effective


class Policy(nn.Module):
    taps = 4

    def __init__(self, width=96):
        super().__init__()
        self.hidden = nn.ModuleList(
            [
                nn.Linear(18, width, bias=False),
                nn.Linear(width + 10, width, bias=False),
                nn.Linear(width, 4 * width, bias=False),
                nn.Linear(4 * width, 18, bias=False),
            ]
        )
        self.ablation = ""
        self.register_buffer("fit_stats", torch.zeros(3), persistent=False)
        self.width = width
        self.project_()

    @torch.no_grad()
    def project_(self):
        # Actual optimizer parameters live on row spheres. An exactly zero row
        # has no direction, so use a fixed canonical vector for that case.
        for layer in self.hidden:
            r = length(layer.weight)
            w = ratio(layer.weight, r)
            w[:, 0].add_((r[:, 0] == 0).to(w.dtype))
            layer.weight.copy_(w)

    @torch.no_grad()
    def bounds(self):
        rows = torch.cat([length(m.weight) for m in self.hidden])
        return rows.amax(), (rows - 1.0).abs().amax()

    def initial_history(self, x):
        return x.new_zeros((*x.shape[:-1], 24))

    @torch.no_grad()
    def commit(self, history, gradient, applied, accepted, pinned, reset=None):
        fixed = pinned.reshape(-1, gradient.size(1), 1)
        new = torch.cat((gradient, applied, history[..., :-6]), -1).masked_fill(
            fixed, 0.0
        )
        h = torch.where(accepted[:, None, None], new, history)
        return h if reset is None else h.masked_fill(reset[:, None, None], 0.0)

    @torch.no_grad()
    def classical_(self):
        # This parameter choice gives d=-tau*g. All rows have unit norm.
        u, w, j, _ = [m.weight for m in self.hidden]
        u.zero_()
        u[:, 0] = -1.0
        w.zero_()
        t = 2 * math.sqrt(3 / self.width)
        w[:, self.width + 2 : self.width + 5] = t
        # The first two norms coincide for every input, so the padding cancels.
        w[:, 0] = math.sqrt((1 - 3 * t * t) / 2)
        w[:, 1] = -w[:, 0]
        j.zero_()
        j[:, 0] = 1 / math.sqrt(2.0)
        j[:, 1] = -j[:, 0]
        return self

    def forward(
        self, *, gradient, history, q, graph, root, pinned, trace=False, details=False
    ):
        b, n, _ = gradient.shape
        fixed = pinned.reshape(-1, n, 1)
        h = history.detach()
        if self.ablation == "no_history":
            h = torch.zeros_like(h)
        vec, scal, a = encode(
            gradient.detach(),
            h,
            q.detach(),
            graph,
            fixed,
            self.ablation == "frozen",
            self.fit_stats if trace else None,
        )
        views = (
            tuple(p[None].expand(b, *p.shape) for p in self.parameters())
            if trace
            else None
        )

        def mat(x, i):
            return torch.bmm(x, views[i].mT) if trace else self.hidden[i](x)

        v = mat(vec.transpose(-2, -1).flatten(1, 2), 0).unflatten(1, (n, 3))
        norms = torch.linalg.vector_norm(v, dim=2)
        h = F.leaky_relu(mat(torch.cat((norms, scal), -1), 1), 0.1)
        skip = (v * h.unsqueeze(2)).sum(-1)
        # Predict the residual in the 18 input channels directly. Passing it
        # through the learned 96x18 encoder again would hide 78 rows from
        # every state. The skip and residual have fixed fan-in factors.
        r = mat(F.leaky_relu(mat(h, 2), 0.1), 3)
        res = (vec * r.unsqueeze(-1)).sum(-2)
        c = skip / math.sqrt(3 * self.width) + res / math.sqrt(3 * 18)
        d = synthesis(a, c)
        if details:
            return d, torch.where(a > 0, c, 0.0), a
        return (d, views) if trace else d
