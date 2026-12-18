"""Distill a symmetric positive definite two-dimensional SMCG model."""

import torch
from torch import nn
from training.smcg_step import _solve, raw_solve
from nedo.nn.network import make_scale_head


def dot(x, y):
    return (x * y).sum((1, 2))


def features(u, v, b, diag, graph):
    diag = diag.clamp_min(1e-8)
    z = torch.cat((u, v), -1)
    mu, mv = graph.neighbor_mean(z.flatten(0, 1)).reshape_as(z).chunk(2, -1)
    a = dot(u, diag * u).clamp_min(1e-8)
    c = dot(v, diag * v)
    c = torch.where(c > 0, c, a)
    ac = (a * c).sqrt()
    norm = b.norm(dim=(1, 2)).clamp_min(1e-12)
    av = diag.mean((1, 2))
    inputs = torch.stack(
        [
            a.log(),
            c.log(),
            av.log(),
            diag.amax((1, 2)).log(),
            diag.amin((1, 2)).log(),
            dot(u, diag * v) / ac,
            dot(u, mu),
            dot(v, mv),
            dot(u, mv),
            dot(v, mu),
            dot(u, diag * mu) / a,
            dot(v, diag * mv) / c,
            dot(u, diag * mv) / ac,
            dot(v, diag * mu) / ac,
            dot(mu, mu),
            dot(mv, mv),
            dot(mu, mv),
            dot(u, b) / norm,
            dot(v, b) / norm,
            dot(mu, b) / norm,
            dot(mv, b) / norm,
            u.abs().amax((1, 2)),
            v.abs().amax((1, 2)),
            dot(u, v.abs()),
            dot(v, u.abs()),
            dot(v, v),
        ],
        1,
    )
    return inputs, torch.stack([a, c], 1)


def encode(u, v, au, av, scale):
    a = dot(u, au).clamp_min(1e-18)
    c = dot(v, av).clamp_min(1e-18)
    rho = 0.5 * (dot(u, av) + dot(v, au)) / (a * c).sqrt()
    return torch.stack(
        [
            (a / scale[:, 0]).log(),
            (c / scale[:, 1]).log(),
            rho.clamp(-0.9999, 0.9999).atanh(),
        ],
        1,
    )


def decode(y, scale):
    a, c = (scale * y[:, :2].clamp(-8, 8).exp()).unbind(1)
    cross = y[:, 2].tanh().clamp(-0.9999, 0.9999) * (a * c).sqrt()
    return a, c, cross


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(26))
        self.register_buffer("std", torch.ones(26))
        self.net = nn.Sequential(
            nn.Linear(26, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 3)
        )

    def forward(self, x):
        return self.net(((x - self.mean) / self.std).clamp(-8, 8))

    def solve(self, u, v, second, b, diagonal, graph):
        x, scale = features(u, v, b, diagonal, graph)
        return solve_matrix(self(x), scale, u, v, second, b)


def solve_matrix(y, scale, u, v, second, b):
    a, c, cross = decode(y, scale)
    c = torch.where(second[:, 0], c, 0)
    cross = torch.where(second[:, 0], cross, 0)
    return _solve(
        u,
        -b.flatten(1),
        u.flatten(1),
        v.flatten(1),
        second,
        a[:, None].clamp_min(1e-6),
        c[:, None].clamp_min(1e-6),
        cross[:, None],
    )


def diagonal_scale(u, v, diag):
    # The same physical units as the original regression targets. These
    # two values only rescale the output and never enter the pooled MLP.
    diag = diag.clamp_min(1e-8)
    a = dot(u, diag * u).clamp_min(1e-18)
    c = dot(v, diag * v)
    return torch.stack((a, torch.where(c > 0, c, a)), 1)


class PooledHead(nn.Module):
    def __init__(self, width=96):
        super().__init__()
        self.scale_head = make_scale_head(width)

    def forward(self, pooled):
        return self.scale_head(pooled.detach())

    def solve(self, u, v, second, b, diagonal, pooled):
        return solve_matrix(
            self(pooled), diagonal_scale(u, v, diagonal), u, v, second, b
        )


class VertexHead(nn.Module):
    """Sum local PSD contributions in the current two-dimensional basis."""

    def __init__(self, width=96):
        super().__init__()
        self.scale_head = make_scale_head(width)

    def forward(self, hidden, u, v, diagonal):
        # This branch cannot differentiate through the features or either basis vector.
        hidden = hidden.detach().float()
        u, v = u.detach(), v.detach()
        diagonal = diagonal.detach().clamp_min(1e-8)
        y = self.scale_head(hidden)
        du = (diagonal * u.square()).sum(-1)
        dv = (diagonal * v.square()).sum(-1)
        a = du * y[..., 0].clamp(-8, 8).exp()
        c = dv * y[..., 1].clamp(-8, 8).exp()
        # Form the geometric mean without differentiating sqrt at zero.
        cross = (
            (du * dv).sqrt()
            * (0.5 * y[..., :2].clamp(-8, 8).sum(-1)).exp()
            * y[..., 2].tanh()
        )
        aa, cc = a.sum(1).clamp_min(1e-20), c.sum(1).clamp_min(1e-20)
        rho = cross.sum(1) / (aa * cc).clamp_min(1e-38).sqrt()
        return torch.stack(
            (
                (aa / du.sum(1).clamp_min(1e-20)).log(),
                (cc / dv.sum(1).clamp_min(1e-20)).log(),
                rho.clamp(-0.9999, 0.9999).atanh(),
            ),
            1,
        )

    def solve_raw(self, d, s, second, b, diagonal, hidden):
        # The trained vertex head uses the history component transverse to d.
        # Its dimensionless outputs are invariant under column rescaling.
        t, _ = transverse(d, s)
        y = self(hidden, d, t, diagonal)
        a, c, cross = decode(y, diagonal_scale(d, t, diagonal))
        return raw_solve(d, t, second, -b, a[:, None], c[:, None], cross[:, None])

    def solve(self, u, v, second, b, diagonal, hidden):
        return solve_matrix(
            self(hidden, u, v, diagonal),
            diagonal_scale(u, v, diagonal),
            u,
            v,
            second,
            b,
        )


def transverse(d, s):
    p = (dot(d, s) / dot(d, d).clamp_min(1e-30))[:, None, None]
    return s - p * d, p


def raw_teacher_columns(d, s, ad, ass):
    t, p = transverse(d, s)
    return t, ass - p * ad


compiled_raw_teacher_columns = torch.compile(raw_teacher_columns, fullgraph=True, dynamic=True)


def make_curvature_head(mode, width):
    if mode == "vertex":
        return VertexHead(width)
    if mode == "pooled":
        return PooledHead(width)
    return Head()


def label(u, v, b, diag, graph, active, au, av, pooled=None):
    if pooled is None:
        x, scale = features(u, v, b, diag, graph)
    else:
        # The last column is a loss mask, excluded from the head input.
        x = torch.cat((pooled.detach(), (dot(v, v) > 0).to(v.dtype)[:, None]), 1)
        scale = diagonal_scale(u, v, diag)
    y = encode(u, v, au, av, scale)
    y[:, 1:] = torch.where(x[:, -1:] > 0.5, y[:, 1:], 0.0)
    good = active & (dot(u, au) > 0) & ((x[:, -1] < 0.5) | (dot(v, av) > 0))
    return torch.cat(
        [x, y, scale, dot(u, b)[:, None], dot(v, b)[:, None], good[:, None]], 1
    )


class Recorder:
    def __init__(self, pooled_width=None):
        self.buf = torch.zeros(
            50, 34 if pooled_width is None else pooled_width + 9, device="cuda"
        )
        self.idx = torch.zeros(1, device="cuda", dtype=torch.long)
        self.label = torch.compile(label, fullgraph=True, dynamic=True)

    def reset(self):
        self.buf.zero_()
        self.idx.zero_()

    def record(self, *args):
        self.buf.index_copy_(0, self.idx, self.label(*args))
        self.idx.add_(1)

    def valid(self):
        return self.buf[(self.buf[:, -1] > 0) & self.buf.isfinite().all(1)].clone()


def distillation_loss(head, rows, u, step, active, prediction=None):
    # The teacher used this round's basis, but cannot move with the student in backward.
    rows = rows.detach()
    good = active & (rows[:, -1] > 0) & torch.isfinite(rows).all(1)
    rows = torch.where(good[:, None], rows, 0.0)
    pred = (
        prediction
        if prediction is not None
        else head(rows[:, :-9] if isinstance(head, PooledHead) else rows[:, :-8])
    )
    diff = torch.nn.functional.smooth_l1_loss(
        pred, rows[:, -8:-5], reduction="none", beta=0.1
    )
    second = rows[:, -9] > 0.5
    curvature = diff[:, 0] + torch.where(second, diff[:, 1] + 2 * diff[:, 2], 0.0)
    matrix = torch.where(good, curvature, 0.0)
    if u is None:
        total = matrix.sum()
        count = good.sum()
        zero = total.new_zeros(())
        return total / count.clamp_min(1), torch.stack(
            (zero, zero, total.detach(), count)
        )
    target = torch.where(good[:, None, None], step.detach(), 0.0)
    length = target.norm(dim=(1, 2), keepdim=True)
    target = target / length.clamp_min(1e-12)
    # In 1D the teacher is collinear by construction and supplies no angular signal.
    direction_mask = good & second & (length.flatten() > 1e-12)
    cosine = dot(torch.where(direction_mask[:, None, None], u, 0.0), target)
    angle = torch.where(direction_mask, 1 - cosine, 0.0)
    stats = torch.stack((angle.sum(), direction_mask.sum(), matrix.sum(), good.sum()))
    return (
        stats[0] / stats[1].clamp_min(1) + stats[2] / stats[3].clamp_min(1)
    ), stats.detach()


compiled_loss = torch.compile(distillation_loss, fullgraph=True, dynamic=True)
compiled_label = torch.compile(label, fullgraph=True, dynamic=True)
