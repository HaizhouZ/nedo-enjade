"""Local NeDO-FB model. Adapted from NeDO under Apache-2.0.
RMS features and both heads have no saturation or output clipping.
"""

from typing import NamedTuple
import math
import torch
from torch import nn
from .protocol import CONFIG, read


class History(NamedTuple):
    last_gradient: torch.Tensor
    last_update: torch.Tensor
    log_scale: torch.Tensor


def features(g, history, pinned):
    mask = pinned[None, :, None]
    g = g.detach().masked_fill(mask, 0)
    peak = g.abs().amax((1, 2), keepdim=True)
    scaled = g / torch.where(peak > 0, peak, 1.0)
    count = (3 * (~pinned).sum()).clamp_min(1)
    rms = peak * (scaled.square().sum((1, 2), keepdim=True) / count).sqrt()
    # A zero gradient has no scale. Do not divide the previous gradient by zero.
    rms = torch.where(rms > 0, rms, 1.0)
    return torch.cat(
        (
            g / rms,
            history.last_gradient.masked_fill(mask, 0) / rms,
            history.last_update.masked_fill(mask, 0) / history.log_scale.exp(),
        ),
        -1,
    ), g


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
        self.initial_scale = CONFIG.initial_scale
        self.input_encoder = nn.Sequential(nn.Linear(9, w), nn.SiLU(), nn.Linear(w, w))
        self.blocks = nn.ModuleList(Block(w) for _ in range(CONFIG.depth))
        self.output_norm = nn.LayerNorm(w)
        self.direction_head = nn.Sequential(nn.Linear(w, w), nn.SiLU(), nn.Linear(w, 3))
        self.scale_head = nn.Sequential(nn.Linear(w, w), nn.SiLU(), nn.Linear(w, 3))
        # Both output heads start at zero, so the first log-scale update is neutral.
        for head in (self.direction_head, self.scale_head):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def initial_history(self, x):
        return History(
            torch.zeros_like(x),
            torch.zeros_like(x),
            x.new_full((x.shape[0], 1, 3), math.log(self.initial_scale)),
        )

    def forward(self, *, gradient, history, pinned, graph):
        x, g = features(gradient, history, pinned)
        x = self.input_encoder(x.flatten(0, 1))
        for block in self.blocks:
            x = block(x, graph)
        hidden = self.output_norm(x).reshape(*g.shape[:2], -1)
        direction = NormalizeBackward.apply(self.direction_head(hidden))
        log_scale = history.log_scale + NormalizeBackward.apply(
            self.scale_head(hidden.mean(1, keepdim=True))
        )
        dx = direction * log_scale.exp()
        return dx, History(g, dx, log_scale)


def build_model(device, checkpoint=None):
    net = NeDOFB().to(device)
    if checkpoint is not None:
        net.load_state_dict(checkpoint["network"], strict=True)
    return net


def load_eval(path, device="cuda"):
    checkpoint = read(path)
    return build_model(device, checkpoint).eval(), checkpoint["step"]
