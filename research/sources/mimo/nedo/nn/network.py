from dataclasses import dataclass
import math

import torch
from torch import nn

from ..state import History

MIN_LOG_SCALE = -20.0


def soft_clip(value: torch.Tensor) -> torch.Tensor:
    return 10.0 * torch.tanh(value / 10.0)


def free_rms(value: torch.Tensor, pinned: torch.Tensor) -> torch.Tensor:
    peak = value.abs().amax(dim=(1, 2), keepdim=True)
    scaled = value / torch.where(peak > 0, peak, torch.ones_like(peak))
    count = ((~pinned).sum() * value.shape[-1]).clamp_min(1)
    mean_square = scaled.square().sum(dim=(1, 2), keepdim=True) / count
    tiny = torch.finfo(value.dtype).tiny
    return (peak * mean_square.clamp_min(tiny).sqrt()).clamp_min(tiny)


def feature_channels(raw_gradient, history, mask, gradient_rms, update_scale):
    return torch.cat((
        soft_clip(raw_gradient / gradient_rms),
        soft_clip(history.last_gradient.masked_fill(mask, 0) / gradient_rms),
        soft_clip(history.last_update.masked_fill(mask, 0) / update_scale),
    ), dim=-1)


def node_features(
    *, gradient: torch.Tensor, history: History, pinned: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    mask = pinned[None, :, None]
    raw_gradient = gradient.detach().masked_fill(mask, 0)
    gradient_rms = free_rms(raw_gradient, pinned)
    tiny = torch.finfo(history.last_update.dtype).tiny
    update_scale = history.log_scale.exp().clamp_min(tiny)
    return feature_channels(raw_gradient, history, mask, gradient_rms, update_scale), raw_gradient


def active_energy_features(gradient, history, pinned, curvature):
    mask = pinned[None, :, None]
    raw = gradient.detach().masked_fill(mask, 0)
    diagonal = curvature.detach().clamp_min(torch.finfo(raw.dtype).tiny)
    whitened = raw / diagonal
    node_peak = whitened.abs().amax(dim=-1, keepdim=True)
    peak = node_peak.amax(dim=1, keepdim=True)
    active = (~mask) & (node_peak > peak * 1e-6)
    scaled = whitened / torch.where(peak > 0, peak, 1)
    count = (active.sum(dim=(1, 2), keepdim=True) * raw.shape[-1]).clamp_min(1)
    rms = peak * (scaled.square().masked_fill(~active, 0).sum(dim=(1, 2), keepdim=True) / count).sqrt()
    scale = torch.where(rms > 0, rms, 1)
    previous = history.last_gradient.masked_fill(mask, 0) / diagonal
    displacement = history.last_update.masked_fill(mask, 0)
    return torch.cat(tuple(soft_clip(value / scale) for value in (whitened, previous, displacement)),
                     dim=-1), raw


def scalar_energy_features(gradient, history, pinned):
    """Use one positive scalar for each sample's gradient and displacement channels."""
    mask = pinned[None, :, None]
    raw = gradient.detach().masked_fill(mask, 0)
    previous = history.last_gradient.detach().masked_fill(mask, 0)
    displacement = history.last_update.detach().masked_fill(mask, 0)
    gradient_scale = torch.maximum(raw.abs().amax(dim=(1, 2), keepdim=True),
                                   previous.abs().amax(dim=(1, 2), keepdim=True))
    update_scale = displacement.abs().amax(dim=(1, 2), keepdim=True)
    gradient_scale = torch.where(gradient_scale > 0, gradient_scale, 1)
    update_scale = torch.where(update_scale > 0, update_scale, 1)
    return torch.cat((raw / gradient_scale, previous / gradient_scale,
                      displacement / update_scale), dim=-1), raw


@dataclass(frozen=True)
class MeshGraph:
    neighbors: torch.Tensor
    row_ptr: torch.Tensor

    @classmethod
    def build(cls, edges: torch.Tensor, vertices: int) -> "MeshGraph":
        sources, destinations = edges
        neighbors = sources[destinations.argsort(stable=True)]
        counts = torch.bincount(destinations, minlength=vertices)
        row_ptr = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
        return cls(neighbors, row_ptr)

    def neighbor_mean(self, values):
        mean = torch.nn.functional.embedding_bag(
            self.neighbors, values.flatten(1).float(), self.row_ptr,
            mode="mean", include_last_offset=True)
        return mean.to(values.dtype).reshape_as(values)


class MeanGraphBlock(nn.Module):
    def __init__(self, width: int, *, bias=True):
        super().__init__()
        self.norm1 = nn.LayerNorm(width, bias=bias)
        self.projection = nn.Linear(width, width, bias=bias)
        self.norm2 = nn.LayerNorm(width, bias=bias)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width, bias=bias), nn.GELU(),
                                 nn.Linear(4 * width, width, bias=bias))

    def forward(self, x: torch.Tensor, graph: MeshGraph) -> torch.Tensor:
        mean = graph.neighbor_mean(self.norm1(x))
        x = x + self.projection(mean)
        return x + self.mlp(self.norm2(x))


def make_scale_head(width):
    head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 3))
    nn.init.zeros_(head[-1].weight)
    nn.init.constant_(head[-1].bias, math.log(3.0))
    return head


class LearnedOptimizer(nn.Module):
    """Graph neural optimizer predicting per-vertex updates and adaptive log step scales."""

    def __init__(self, width: int = 96, depth: int = 1, initial_scale: float = 1e-4,
                 context_channels: int = 0, direction_only: bool = False,
                 scalar_features: bool = False):
        super().__init__()
        self.width = width
        self.depth = depth
        self.initial_scale = initial_scale
        self.context_channels = context_channels
        self.direction_only = direction_only
        self.scalar_features = scalar_features
        bias = not direction_only
        self.input_encoder = nn.Sequential(nn.Linear(9 + context_channels, width, bias=bias),
                                           nn.SiLU(), nn.Linear(width, width, bias=bias))
        self.blocks = nn.ModuleList(MeanGraphBlock(width, bias=bias) for _ in range(depth))
        self.output_norm = nn.LayerNorm(width, bias=bias)
        self.direction_head = nn.Sequential(nn.Linear(width, width, bias=bias), nn.SiLU(),
                                            nn.Linear(width, 3, bias=bias))
        if direction_only:
            nn.init.normal_(self.direction_head[-1].weight, std=1e-3)
        else:
            nn.init.zeros_(self.direction_head[-1].weight)
            nn.init.zeros_(self.direction_head[-1].bias)
            self.scale_head = make_scale_head(width)

    def forward(
        self, *, gradient: torch.Tensor, history: History,
        pinned: torch.Tensor, graph: MeshGraph, node_context: torch.Tensor | None = None,
        local_curvature: torch.Tensor | None = None, return_pooled: bool = False,
        return_vertices: bool = False, temporal=None,
    ) -> tuple[torch.Tensor, History] | tuple[torch.Tensor, History, torch.Tensor]:
        batch, vertices, _ = gradient.shape
        if self.direction_only and self.scalar_features:
            features, raw_gradient = scalar_energy_features(gradient, history, pinned)
        elif self.direction_only:
            if local_curvature is None:
                raise ValueError("The SMCG direction network requires current local curvature")
            features, raw_gradient = active_energy_features(gradient, history, pinned, local_curvature)
        else:
            features, raw_gradient = node_features(gradient=gradient, history=history, pinned=pinned)
        if self.context_channels:
            if node_context is None or node_context.shape != (batch, vertices, self.context_channels):
                raise ValueError("Expected per-vertex solver context")
            features = torch.cat((features, node_context.detach().to(features)), dim=-1)
        if temporal is None:
            hidden, direction = self.encode(features.flatten(0, 1), graph)
        else:
            from training.fb.m3 import recurrent
            x = self.input_encoder(features.flatten(0, 1).to(self.input_encoder[0].weight.dtype))
            block = self.blocks[0]
            x = x + block.projection(graph.neighbor_mean(block.norm1(x)))
            residual, memory = recurrent(self.memory, block.norm2(x), temporal)
            hidden = self.output_norm(x + residual.to(x.dtype))
            direction = torch.tanh(self.direction_head(hidden))
        hidden = hidden.reshape(batch, vertices, *hidden.shape[1:])
        direction = direction.reshape(batch, vertices, 3)
        if self.direction_only:
            state = History(raw_gradient, direction, None)
            if temporal is not None:
                return direction, state, hidden.detach(), memory
            if return_vertices:
                return direction, state, hidden.detach()
            if return_pooled:
                return direction, state, hidden.detach().mean(dim=1).float()
            return direction, state
        controller = self.scale_controller(hidden.mean(dim=1, keepdim=True))
        log_scale = (history.log_scale + controller.to(history.log_scale.dtype)).clamp_min(MIN_LOG_SCALE)
        update = log_scale.exp() * direction
        return update, History(raw_gradient, update, log_scale)

    def encode(self, features: torch.Tensor, graph: MeshGraph) -> tuple[torch.Tensor, torch.Tensor]:
        dtype = self.input_encoder[0].weight.dtype
        hidden = self.input_encoder(features.to(dtype))
        for block in self.blocks:
            hidden = block(hidden, graph)
        normalized = self.output_norm(hidden)
        return normalized, torch.tanh(self.direction_head(normalized))

    def initial_history(self, positions):
        if self.direction_only:
            return History(torch.zeros_like(positions), torch.zeros_like(positions), None)
        return History.zeros(positions, self.initial_scale)

    def scale_controller(self, features):
        return 2.0 * torch.tanh(self.scale_head(features) / 2.0) - 1.0
