"""Optional JAX encoder for the packed NeDO trainer."""
import os

import torch
from torch.nn import functional as F

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
from jax import numpy as jnp
from jax.dlpack import from_dlpack
from torch.utils.dlpack import from_dlpack as to_torch


def _gather(values, neighbors, row_ptr, transpose):
    start, end = row_ptr[:-1], row_ptr[1:]
    degree = jnp.maximum(end - start, 1)

    def add_neighbor(offset, acc):
        edge = start + offset
        matches = edge < end
        source = neighbors[jnp.minimum(edge, neighbors.size - 1)]
        contribution = values[source]
        if transpose:
            contribution = contribution / degree[source, None]
        return acc + jnp.where(matches[:, None], contribution, 0)

    output = jax.lax.fori_loop(0, jnp.max(end - start), add_neighbor, jnp.zeros_like(values))
    return output if transpose else output / degree[:, None]


@jax.custom_vjp
def _neighbor_mean(values, neighbors, row_ptr):
    return _gather(values, neighbors, row_ptr, False)


def _neighbor_forward(values, neighbors, row_ptr):
    return _neighbor_mean(values, neighbors, row_ptr), (neighbors, row_ptr)


def _neighbor_backward(topology, gradient):
    neighbors, row_ptr = topology
    return _gather(gradient, neighbors, row_ptr, True), None, None


_neighbor_mean.defvjp(_neighbor_forward, _neighbor_backward)


class _JaxEncode(torch.autograd.Function):
    @staticmethod
    def forward(ctx, encoder, features, neighbors, row_ptr, flat):
        outputs, ctx.pullback = encoder.forward(
            from_dlpack(flat.detach()), from_dlpack(features), from_dlpack(neighbors), from_dlpack(row_ptr))
        return tuple(to_torch(item) for item in outputs)

    @staticmethod
    def backward(ctx, hidden, direction):
        gradient = JaxEncoder.backward(ctx.pullback, from_dlpack(hidden.contiguous()),
                                       from_dlpack(direction.contiguous()))
        return None, None, None, None, to_torch(gradient)


class JaxEncoder:
    def __init__(self, network):
        self.parameters = tuple((name, param) for name, param in network.named_parameters()
                                if not name.startswith("scale_head."))
        layout = []
        cursor = 0
        for name, param in self.parameters:
            end = cursor + param.numel()
            layout.append((name, cursor, end, tuple(param.shape)))
            cursor = end

        def encode(flat, features, neighbors, row_ptr):
            weights = {name: flat[lo:hi].reshape(shape) for name, lo, hi, shape in layout}

            def linear(x, layer):
                return jnp.matmul(x, weights[layer + ".weight"].T, precision="highest") + weights[layer + ".bias"]

            def norm(x, layer):
                centered = x - x.mean(axis=-1, keepdims=True)
                normalized = centered * jax.lax.rsqrt((centered ** 2).mean(axis=-1, keepdims=True) + 1e-5)
                return normalized * weights[layer + ".weight"] + weights[layer + ".bias"]

            hidden = linear(jax.nn.silu(linear(features, "input_encoder.0")), "input_encoder.2")
            for index in range(network.depth):
                block = f"blocks.{index}"
                mean = _neighbor_mean(norm(hidden, block + ".norm1"), neighbors, row_ptr)
                hidden = hidden + linear(mean, block + ".projection")
                mlp = linear(norm(hidden, block + ".norm2"), block + ".mlp.0")
                hidden = hidden + linear(jax.nn.gelu(mlp, approximate=False), block + ".mlp.2")
            hidden = norm(hidden, "output_norm")
            direction = linear(jax.nn.silu(linear(hidden, "direction_head.0")), "direction_head.2")
            return hidden, jnp.tanh(direction)

        self.forward = jax.jit(lambda flat, features, neighbors, row_ptr: jax.vjp(
            lambda packed_weights: encode(packed_weights, features, neighbors, row_ptr), flat))

    @staticmethod
    @jax.jit
    def backward(pullback, hidden, direction):
        return pullback((hidden, direction))[0]

    def __call__(self, features, graph):
        vertices = len(features)
        edges = graph.neighbors.numel()
        # Bucket tensor sizes for JIT. Padding vertices have no edges and are
        # discarded before pooling, so they never contribute to the loss.
        vertex_padding = (-vertices) % 8192
        edge_padding = (-edges) % 65536
        features = F.pad(features, (0, 0, 0, vertex_padding))
        neighbors = F.pad(graph.neighbors.int(), (0, edge_padding))
        row_ptr = F.pad(graph.row_ptr.int(), (0, vertex_padding), value=edges)
        flat = torch.cat([parameter.reshape(-1) for _, parameter in self.parameters])
        hidden, direction = _JaxEncode.apply(self, features, neighbors, row_ptr, flat)
        return hidden[:vertices], direction[:vertices]
