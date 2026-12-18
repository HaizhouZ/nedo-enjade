"""Local NeDO-FB model. Adapted from NeDO under Apache-2.0.
Single displacement head. Physical feature units are checkpoint metadata.
"""

from typing import NamedTuple
import torch
from torch import nn
from .protocol import CONFIG, read


class History(NamedTuple):
    last_gradient: torch.Tensor
    last_update: torch.Tensor


def smooth(x, graph, root):
    # T = (I + D_degree^-1/2 adjacency D_degree^-1/2)/2
    flat = x.flatten(0, 1)
    mixed = graph.neighbor_mean(flat / root) * root
    return 0.5 * (flat + mixed).view_as(x)


def policy_inputs(g, history, k):
    mass, cloth, contact = k.unbind(-1)
    if CONFIG.probe == "static":
        contact = torch.zeros_like(contact)
    d = mass + cloth + contact
    p = d.rsqrt().unsqueeze(-1)
    v = history.last_update / p
    y = (g - history.last_gradient) * p
    r = g * p
    # The three vectors have units sqrt(J). Only the coefficient net uses ratios.
    vs = (v * v).sum(-1)
    ys = (y * y).sum(-1)
    rs = (r * r).sum(-1)
    scale = vs + ys + rs
    safe = torch.where(scale > 0, scale, 1.0)
    x = torch.stack(
        (
            mass / d,
            cloth / d,
            contact / d,
            vs / safe,
            ys / safe,
            rs / safe,
            (v * y).sum(-1) / safe,
            (v * r).sum(-1) / safe,
            (y * r).sum(-1) / safe,
        ),
        -1,
    )
    return x, p, r, ((mass + cloth) / d).unsqueeze(-1)


class NormalizeBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x

    @staticmethod
    def backward(ctx, g):
        peak = g.abs().amax((1, 2), keepdim=True)
        h = g / torch.where(peak > 0, peak, 1.0)
        norm = h.square().sum((1, 2), keepdim=True).sqrt()
        return h / torch.where(norm > 0, norm, 1.0)


class Block(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.norm1 = nn.LayerNorm(w)
        self.projection = nn.Linear(w, w)
        self.norm2 = nn.LayerNorm(w)
        self.mlp = nn.Sequential(nn.Linear(w, 4 * w), nn.GELU(), nn.Linear(4 * w, w))

    def forward(self, x, graph):
        x = x + self.projection(graph.neighbor_mean(self.norm1(x)))
        return x + self.mlp(self.norm2(x))


class NeDOFB(nn.Module):
    def __init__(self):
        super().__init__()
        w = CONFIG.width
        self.physical = CONFIG.probe not in ("plain", "plainlog")
        self.input_encoder = nn.Sequential(
            nn.Linear(9 if self.physical else 15, w), nn.SiLU(), nn.Linear(w, w)
        )
        self.blocks = nn.ModuleList(Block(w) for _ in range(CONFIG.depth))
        self.output_norm = nn.LayerNorm(w)
        self.direction_head = nn.Sequential(
            nn.Linear(w, w), nn.SiLU(), nn.Linear(w, 2 if self.physical else 3)
        )
        if self.physical:
            with torch.no_grad():
                self.direction_head[-1].weight.mul_(0.1)
                self.direction_head[-1].bias.copy_(torch.tensor([0.55, 0.35]))

    def initial_history(self, x):
        return History(torch.zeros_like(x), torch.zeros_like(x))

    def forward(self, *, gradient, scales, history, pinned, graph, root):
        g = gradient.detach().masked_fill(pinned[None, :, None], 0.0)
        if self.physical:
            ablation = getattr(self, "ablation", "")
            if ablation == "nohist":
                history = self.initial_history(g)
            x, p, r, gate = policy_inputs(g, history, scales)
            if ablation == "constant":
                return -0.5 * p * r, History(g, -0.5 * p * r)
        else:
            x = torch.cat(
                (
                    g / CONFIG.force_unit_N,
                    history.last_gradient / CONFIG.force_unit_N,
                    history.last_update / CONFIG.displacement_unit_m,
                    torch.zeros_like(g),
                    torch.zeros_like(g),
                ),
                dim=-1,
            )
            if CONFIG.probe == "plainlog":
                vectors = x.view(*g.shape[:2], 5, 3)
                lengths = vectors.norm(dim=-1, keepdim=True)
                x = (
                    lengths.log1p() * (vectors / torch.where(lengths > 0, lengths, 1.0))
                ).flatten(-2)
        x = self.input_encoder(x.flatten(0, 1))
        for block in self.blocks:
            x = block(x, graph)
        raw = self.direction_head(self.output_norm(x)).view(*g.shape[:2], -1)
        if self.physical:
            a, c = raw.split(1, -1)
            update = (a.square() + 1.0e-5) * r
            if CONFIG.probe not in ("local", "robustlocal"):
                update = update + gate * smooth(
                    c.square() * smooth(gate * r, graph, root), graph, root
                )
            dx = -p * update
        else:
            dx = CONFIG.displacement_unit_m * raw
            dx = dx.masked_fill((g == 0).all((1, 2), keepdim=True), 0.0)
        dx = NormalizeBackward.apply(dx.masked_fill(pinned[None, :, None], 0.0))
        return dx, History(g, dx)


def build_model(device, checkpoint=None):
    if CONFIG.probe in ("vector", "vlog", "mixed", "context"):
        from .vector import VectorGNN

        net = VectorGNN().to(device)
    else:
        net = NeDOFB().to(device)
    if checkpoint is not None:
        net.load_state_dict(checkpoint["network"], strict=True)
    return net


def load_eval(path, device="cuda", legacy=False):
    checkpoint = read(path, legacy=legacy)
    return build_model(device, checkpoint).eval(), checkpoint["step"]
