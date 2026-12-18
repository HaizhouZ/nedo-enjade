"""Batch independent cloth graphs without padding or sharing neighborhood edges."""
import torch

from nedo.nn.network import MIN_LOG_SCALE, MeshGraph, node_features
from nedo.state import History


class HeadGradient(torch.autograd.Function):
    """Normalize each mesh at each head, then average over the sampled batch."""

    @staticmethod
    def forward(ctx, value, sizes):
        ctx.sizes = sizes
        return value

    @staticmethod
    def backward(ctx, gradient):
        parts = gradient.split(ctx.sizes)
        peaks = torch.stack(torch._foreach_norm(parts, float("inf")))
        scaled = torch._foreach_div(parts, torch.where(peaks > 0, peaks, 1.).unbind())
        norms = torch.stack(torch._foreach_norm(scaled, 2))
        denom = torch.where(norms > 0, norms, 1.) * len(parts)
        return torch.cat(torch._foreach_div(scaled, denom.unbind())), None


def packed_updates(network, encode, inputs, *, graph_type=MeshGraph, feature_builder=None,
                   head_norm=False):
    if not inputs:
        return []
    sizes = [item["gradient"].shape[1] for item in inputs]
    if feature_builder is None:
        items = [node_features(gradient=item["gradient"], history=item["history"],
                               pinned=item["pinned"]) for item in inputs]
        features = torch.cat([feature[0] for feature, _ in items])
        gradients = [gradient for _, gradient in items]
    else:
        features, gradients = feature_builder(inputs, sizes)

    neighbors, rows, vertex_offsets, edge_offsets = [], [], [], []
    vertex_offset = edge_offset = 0
    for item, size in zip(inputs, sizes):
        graph = item["graph"]
        neighbors.append(graph.neighbors)
        rows.append(graph.row_ptr[:-1])
        vertex_offsets.append(vertex_offset)
        edge_offsets.append(edge_offset)
        vertex_offset += size
        edge_offset += graph.neighbors.numel()
    neighbors = torch._foreach_add(neighbors, vertex_offsets)
    rows = [*torch._foreach_add(rows, edge_offsets), rows[-1].new_full((1,), edge_offset)]
    graph = graph_type(torch.cat(neighbors), torch.cat(rows))
    hidden, directions = encode(features, graph)
    means = torch.stack([part.mean(dim=0) for part in hidden.split(sizes)])
    controls = network.scale_controller(means)
    if head_norm:
        directions = HeadGradient.apply(directions, sizes)
        controls = HeadGradient.apply(controls, [1] * len(sizes))
    previous = torch.stack([item["history"].log_scale for item in inputs])
    scales = (previous + controls[:, None, None, :].to(previous.dtype)).clamp_min(MIN_LOG_SCALE)
    updates = torch._foreach_mul(
        [part.unsqueeze(0) for part in directions.split(sizes)], list(scales.exp().unbind()),
    )
    return [(update, History(gradient, update, scale))
            for update, gradient, scale in zip(updates, gradients, scales.unbind())]
