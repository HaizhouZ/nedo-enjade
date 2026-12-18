"""Local NeDO-FB model. Adapted from NeDO under Apache-2.0.
RMS features and the single displacement head have no saturation or output clipping.
"""

from typing import NamedTuple
import torch
from torch import nn
from .protocol import CONFIG, read


class History(NamedTuple):
    last_reference: torch.Tensor
    last_update: torch.Tensor


def rms(x, count):
    # The max only rescales the sum of squares. It does not clip the input.
    peak = x.abs().amax((1, 2), keepdim=True)
    scaled = x / torch.where(peak > 0, peak, 1.0)
    return peak * (scaled.square().sum((1, 2), keepdim=True) / count).sqrt()


def features(z, defect, action, history, pinned):
    """All five input vectors are in metres. Scales are local to each sample."""
    mask = pinned[None, :, None]
    z, old, v, defect, action = (
        t.detach().masked_fill(mask, 0)
        for t in (z, history.last_reference, history.last_update, defect, action)
    )
    count = (3 * (~pinned).sum()).clamp_min(1)
    s = rms(z, count)
    joint = torch.maximum(s, torch.maximum(rms(old, count), rms(v, count)))
    curr = torch.where(s > 0, s, 1.0)
    hist = torch.where(joint > 0, joint, 1.0)
    return (
        torch.cat(
            (z / curr, old / hist, v / hist, defect / curr, action / hist), dim=-1
        ),
        s,
        z,
    )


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
        self.input_encoder = nn.Sequential(nn.Linear(15, w), nn.SiLU(), nn.Linear(w, w))
        self.blocks = nn.ModuleList(Block(w) for _ in range(CONFIG.depth))
        self.output_norm = nn.LayerNorm(w)
        self.direction_head = nn.Sequential(nn.Linear(w, w), nn.SiLU(), nn.Linear(w, 3))
        # Start at the physical reference step. The learned term is a correction.
        nn.init.zeros_(self.direction_head[-1].weight)
        nn.init.zeros_(self.direction_head[-1].bias)

    def initial_history(self, x):
        return History(torch.zeros_like(x), torch.zeros_like(x))

    def forward(self, *, reference, defect, action, history, pinned, graph):
        x, scale, z = features(reference, defect, action, history, pinned)
        x = self.input_encoder(x.flatten(0, 1))
        for block in self.blocks:
            x = block(x, graph)
        hidden = self.output_norm(x).reshape(*z.shape[:2], -1)
        correction = NormalizeBackward.apply(self.direction_head(hidden))
        dx = (z + scale * correction).masked_fill(pinned[None, :, None], 0.0)
        return dx, History(z, dx)


def build_model(device, checkpoint=None):
    net = NeDOFB().to(device)
    if checkpoint is not None:
        net.load_state_dict(checkpoint["network"], strict=True)
    return net


def load_eval(path, device="cuda"):
    checkpoint = read(path)
    return build_model(device, checkpoint).eval(), checkpoint["step"]
