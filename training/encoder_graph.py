"""Capture the packed encoder and its backward at bounded CSR bucket sizes."""
import torch
from torch import nn

from training.triton_graph import SymmetricTritonGraph

_VERTEX_BUCKET = 4096
_EDGE_BUCKET = 32768
_MAX_BUCKETS = 16


class _Encoder(nn.Module):
    def __init__(self, network):
        super().__init__()
        self.network = network

    def forward(self, features, neighbors, row_ptr):
        return self.network.encode(features, SymmetricTritonGraph(neighbors, row_ptr))


class EncoderGraph:
    """Replay one packed forward/backward before reusing the bucket buffers."""

    def __init__(self, network):
        self.network = network
        self.encoder = _Encoder(network)
        self.parameter_names, self.parameters = zip(*(
            (name, value) for name, value in self.encoder.named_parameters()
            if not name.startswith("network.scale_head.")
        ))
        self.buckets = {}
        self.replays = 0

    def _encode(self, features, neighbors, row_ptr, *parameters):
        return torch.func.functional_call(
            self.encoder, dict(zip(self.parameter_names, parameters)), (features, neighbors, row_ptr),
        )

    def __call__(self, features, graph):
        vertices = len(features)
        edges = graph.neighbors.numel()
        vertex_capacity = vertices + (-vertices) % _VERTEX_BUCKET
        edge_capacity = max(8 * vertex_capacity, edges + (-edges) % _EDGE_BUCKET)
        key = (vertex_capacity, edge_capacity)
        bucket = self.buckets.get(key)
        if bucket is None:
            if len(self.buckets) >= _MAX_BUCKETS:
                return self.network.encode(features, graph)
            arguments = (
                features.new_zeros((vertex_capacity, features.shape[1])),
                graph.neighbors.new_zeros(edge_capacity),
                graph.row_ptr.new_zeros(vertex_capacity + 1),
            )
        else:
            _, arguments = bucket

        features_buffer, neighbors_buffer, row_buffer = arguments
        features_buffer[:vertices].copy_(features)
        features_buffer[vertices:].zero_()
        neighbors_buffer[:edges].copy_(graph.neighbors)
        row_buffer[:vertices + 1].copy_(graph.row_ptr)
        # Padding rows are disconnected and discarded before per-mesh pooling.
        row_buffer[vertices + 1:].fill_(edges)
        if bucket is None:
            # Give each capture private autograd leaves that share the live weights.
            # Replays read updated weights in place and return gradients to the real leaves.
            capture_parameters = tuple(
                parameter.detach().requires_grad_(parameter.requires_grad)
                for parameter in self.parameters
            )
            replay = torch.cuda.make_graphed_callables(
                self._encode, arguments + capture_parameters,
            )
            self.buckets[key] = replay, arguments
        else:
            replay, _ = bucket

        hidden, direction = replay(*arguments, *self.parameters)
        self.replays += 1
        return hidden[:vertices], direction[:vertices]
