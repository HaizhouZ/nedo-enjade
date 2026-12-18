"""Shared local mean-square fraction for the free-vertex NeDO training graph."""
import torch
from nedo.nn.network import (LearnedOptimizer as DualHead, NormalizeBackward,
                             free_rms, feature_channels, MIN_LOG_SCALE)
from nedo.state import History

RMS_CONFIG = dict(kind="global_one_ring", initial_local_weight=0.5,
                  shared=True, includes_self=True, contact_edges=False)

def mixed_rms(raw, pinned, graph, logit):
    # WorldBatch always builds a disjoint union of free-vertex meshes.
    b, n, _ = raw.shape
    if len(graph.row_ptr) != b*n+1:
        raise ValueError("RMS expects one CSR row per free vertex")
    global_rms = free_rms(raw, pinned)
    # Compute local / global mean square without squaring large physical forces.
    q = (raw / global_rms).square().mean(-1, keepdim=True).reshape(-1, 1)
    deg = (graph.row_ptr[1:] - graph.row_ptr[:-1]).reshape(-1, 1)
    ring = ((q + deg * graph.neighbor_mean(q)) / (1 + deg)).view(b, n, 1)
    w = logit.sigmoid()
    # A fully unloaded sample must not update the logit through a zero divisor.
    tiny = torch.finfo(raw.dtype).tiny
    factor = ((1 - w) + w * ring).clamp_min(tiny).sqrt()
    return torch.where(global_rms > tiny, global_rms * factor, global_rms)

class LearnedOptimizer(DualHead):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.local_logit = torch.nn.Parameter(torch.zeros(1))

    def forward(self, *, gradient, history, pinned, graph):
        mask = pinned[None, :, None]
        raw = gradient.detach().masked_fill(mask, 0)
        rms = mixed_rms(raw, pinned, graph, self.local_logit)
        scale = history.log_scale.exp().clamp_min(torch.finfo(history.last_update.dtype).tiny)
        features = feature_channels(raw, history, mask, rms, scale)
        hidden, direction = self.encode(features.flatten(0, 1), graph)
        hidden = hidden.reshape(*raw.shape[:2], -1)
        direction = NormalizeBackward.apply(direction.reshape_as(raw))
        ctrl = NormalizeBackward.apply(self.scale_controller(hidden.mean(1, keepdim=True)))
        log_scale = (history.log_scale + ctrl.to(history.log_scale.dtype)).clamp_min(MIN_LOG_SCALE)
        update = direction * log_scale.exp()
        return update, History(raw, update, log_scale)

    def forward_packed(self, *args, **kwargs):
        raise NotImplementedError("Use forward with the free-vertex WorldBatch graph to compute learned RMS")
