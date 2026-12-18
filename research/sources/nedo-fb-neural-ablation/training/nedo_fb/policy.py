"""One-hop NeuralUpdate, training and inference. Detached physical observations."""

from typing import NamedTuple
import torch
import triton
import triton.language as tl
from torch import nn
from .protocol import CONFIG


def local_units(metadata, k_contact):
    t, m, E, h = metadata.unbind(-1)
    return torch.stack((1e3 * m / t.square(), 1e3 * E * h, k_contact), -1)


class Graph(NamedTuple):
    dst: torch.Tensor
    src: torch.Tensor
    count: torch.Tensor
    ptr: torch.Tensor
    limit: int


def build_graph(edges, n):
    i, j = edges
    deg = torch.bincount(torch.cat((i, j)), minlength=n)
    lone = torch.where(deg == 0)[0]
    dst, order = torch.cat((i, j, lone)).sort(stable=True)
    src = torch.cat((j, i, lone))[order]
    count = deg.clamp_min(1)
    ptr = torch.nn.functional.pad(count.cumsum(0, dtype=torch.int32), (1, 0))
    return Graph(dst, src, count, ptr, triton.next_power_of_2(int(count.max())))


@triton.jit
def _seg(
    X,
    P,
    CT,
    UP,
    OUT,
    DC,
    N,
    E,
    C: tl.constexpr,
    K: tl.constexpr,
    BK: tl.constexpr,
    SECOND: tl.constexpr,
    BACK: tl.constexpr,
):
    row = tl.program_id(0)
    j = tl.program_id(1) * BK + tl.arange(0, BK)
    b = row // N
    i = row % N
    start = tl.load(P + i)
    size = tl.load(P + i + 1) - start
    k = tl.arange(0, K)
    idx = (b * E + start + k[:, None]) * C + j[None, :]
    m = (k[:, None] < size) & (j[None, :] < C)
    x = tl.load(X + idx, m, 0.0).to(tl.float32)
    node = row * C + j
    if SECOND:
        x += tl.load(CT + node, j < C, 0.0).to(tl.float32)[None, :]
    s = tl.sigmoid(x)
    if BACK:
        if SECOND:
            g = tl.load(UP + idx, m, 0.0).to(tl.float32)
        else:
            g = (tl.load(UP + node, j < C, 0.0).to(tl.float32) / size)[None, :]
        v = g * s * (1.0 + x * (1.0 - s))
        tl.store(OUT + idx, v, m)
        if SECOND:
            tl.store(DC + node, tl.sum(tl.where(m, v, 0.0), axis=0), j < C)
    else:
        if SECOND:
            tl.store(OUT + idx, x * s, m)
        else:
            tl.store(OUT + node, tl.sum(x * s, axis=0) / size, j < C)


class _Neighborhood(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, context, ptr, k):
        b, e, c = x.shape
        n = ptr.numel() - 1
        second = context is not None
        out = x.new_empty((b, e if second else n, c))
        ctx.save_for_backward(x, context, ptr)
        ctx.k = k
        _seg[(b * n, triton.cdiv(c, 128))](
            x, ptr, context, None, out, None, n, e, c, k, 128, second, False
        )
        return out

    @staticmethod
    def backward(ctx, up):
        x, ct, p = ctx.saved_tensors
        b, e, c = x.shape
        n = p.numel() - 1
        dx = torch.empty_like(x)
        dc = None if ct is None else torch.empty_like(ct)
        _seg[(b * n, triton.cdiv(c, 128))](
            x, p, ct, up.contiguous(), dx, dc, n, e, c, ctx.k, 128, ct is not None, True
        )
        return dx, dc, None, None


# Autograd must retain FP32 gradients for the per-example parameter reduction.
class _Mat(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, readout):
        low = w.bfloat16().contiguous()
        ctx.save_for_backward(x, low)
        if readout:
            return torch.bmm(x, low, out_dtype=torch.float32)
        return torch.bmm(x, low)

    @staticmethod
    def backward(ctx, grad):
        x, w = ctx.saved_tensors
        g = grad.bfloat16().contiguous()
        a = torch.bmm(g, w.mT) if ctx.needs_input_grad[0] else None
        return a, torch.bmm(x.mT, g, out_dtype=torch.float32), None


def gram(z):
    x, h, s = z.unbind(-2)
    return torch.stack(
        [(u * v).sum(-1) for u, v in ((x, x), (x, h), (x, s), (h, h), (h, s), (s, s))],
        -1,
    )


class Policy(nn.Module):
    def __init__(self, width=384):
        super().__init__()
        self.physics = CONFIG.probe == "physics"
        self.encode = nn.Linear(18, width)
        self.mix = nn.Linear(width, 296, bias=False)
        self.edge = nn.Linear(19, 296)
        self.vector = nn.Linear(6, 296, bias=False)
        with torch.no_grad():
            for a in (self.encode, self.edge):
                a.weight[:, 12:18].zero_()
                if not self.physics:
                    a.weight = nn.Parameter(
                        torch.cat([a.weight[:, :12], a.weight[:, 18:]], 1)
                    )
                    a.in_features -= 6
            self.vector.weight.zero_()
        self.register_buffer(
            "units", torch.tensor([100.0, 1000.0, 1e6]), persistent=False
        )

    def initial_history(self, rest):
        return rest.new_zeros((*rest.shape[:2], 6))

    @torch.no_grad()
    def commit(self, history, gradient, applied, accepted, pinned):
        new = torch.cat((gradient, applied), -1)
        return torch.where(accepted[:, None, None], new, history).masked_fill(
            pinned.view(-1, new.size(1), 1), 0.0
        )

    @torch.no_grad()
    def pack(self, g, h, q, graph, pinned):
        dst, src, degree, ptr, k = graph
        b, n, _ = g.shape
        mask = pinned.view(-1, n, 1)
        signals = torch.cat(
            (g * 0.01, h[..., :3] * 0.01, h[..., 3:] * 1.0e4), -1
        ).masked_fill(mask, 0.0)
        x = signals.view(b, n, 3, 3)
        lengths = x.square().sum(-1)
        amp = torch.stack((lengths[..., 0], lengths.amax(-1)), -1)
        peak = amp.scatter_reduce(
            1,
            dst[None, :, None].expand(b, -1, 2),
            amp.index_select(1, src),
            "amax",
            include_self=True,
        ).sqrt()
        current, T = peak.split(1, -1)
        inv = torch.where(T > 0, T.reciprocal(), 0.0)
        norm = inv.index_select(1, dst)[:, :, :, None]
        a = x.index_select(1, dst) * norm
        j = x.index_select(1, src) * norm
        alignment = (a[:, :, 0] * j[:, :, 0]).sum(-1, keepdim=True)
        features = [gram(a), gram(j)]
        if self.physics:
            fields = (q / self.units).masked_fill(mask, 0.0)
            features.extend((fields.index_select(1, dst), fields.index_select(1, src)))
        features.extend((alignment, torch.ones_like(alignment)))
        f = torch.cat(features, -1)
        f = torch.nn.functional.pad(f, (0, (-f.size(-1)) % 8)).bfloat16()
        return (
            f,
            torch.cat((a, j), 2),
            (1e-4 * current / degree[None, :, None]).masked_fill(mask, 0.0),
        )

    def forward(self, *, gradient, q, history, pinned, graph, root=None, trace=False):
        b, n, _ = gradient.shape
        f, v, scale = self.pack(gradient, history, q, graph, pinned)
        parts = tuple(p[None].expand(b, *p.shape) for p in self.parameters())
        w, bias, D, B, d, V = parts

        def affine(w, bias, insert):
            if insert:
                w = torch.cat((w, torch.zeros_like(bias[:, :, None])), 2)
            z = torch.cat((w, bias[:, :, None]), 2)
            return torch.nn.functional.pad(z, (0, f.size(-1) - z.size(-1))).mT

        mm = _Mat.apply
        seg = _Neighborhood.apply
        hidden = seg(mm(f, affine(w, bias, True), False), None, graph.ptr, graph.limit)
        context = mm(hidden, D.mT, False)
        act = seg(mm(f, affine(B, d, False), False), context, graph.ptr, graph.limit)
        weights = mm(act, V, True)
        msg = (v * weights.unsqueeze(-1)).sum(2)
        result = scale * msg.new_zeros(b, n, 3).index_add_(1, graph.dst, msg)
        return (result, parts) if trace else result
