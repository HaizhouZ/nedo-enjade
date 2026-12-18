"""Triton neighborhood mean for the undirected graphs used in NeDO training."""

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from typing import NamedTuple


@triton.jit
def _gather_mean(
    values,
    neighbors,
    row_ptr,
    output,
    width: tl.constexpr,
    columns: tl.constexpr,
    edge_tile: tl.constexpr,
    transpose: tl.constexpr,
):
    row = tl.program_id(0)
    start = tl.load(row_ptr + row)
    end = tl.load(row_ptr + row + 1)
    channels = tl.arange(0, columns)
    edges = tl.arange(0, edge_tile)
    partial = tl.full((edge_tile, columns), 0, tl.float32)
    for offset in range(start, end, edge_tile):
        edge = offset + edges
        source = tl.load(neighbors + edge, edge < end, other=0)
        features = tl.load(
            values + source[:, None] * width + channels[None, :],
            (edge[:, None] < end) & (channels[None, :] < width),
            other=0,
        ).to(tl.float32)
        if transpose:
            degree = tl.load(row_ptr + source + 1) - tl.load(row_ptr + source)
            features /= tl.maximum(degree[:, None], 1)
        partial += features
    result = tl.sum(partial, axis=0)
    if not transpose:
        result /= tl.maximum(end - start, 1)
    tl.store(output + row * width + channels, result, channels < width)


def gather(values, neighbors, row_ptr, transpose):
    values = values.contiguous()
    output = torch.empty_like(values)
    rows, width = values.shape
    _gather_mean[(rows,)](
        values,
        neighbors,
        row_ptr,
        output,
        width,
        triton.next_power_of_2(width),
        8,
        transpose,
    )
    return output


class _SymmetricMean(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values, neighbors, row_ptr):
        ctx.save_for_backward(neighbors, row_ptr)
        return gather(values, neighbors, row_ptr, False)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        neighbors, row_ptr = ctx.saved_tensors
        # If A is symmetric, (D^-1 A)^T is A D^-1.
        return gather(grad_output, neighbors, row_ptr, True), None, None


class SymmetricTritonGraph(NamedTuple):
    neighbors: torch.Tensor
    row_ptr: torch.Tensor

    @classmethod
    def build(cls, edges, n):
        src, dst = edges
        ptr = dst.bincount(minlength=n).cumsum(0)
        return cls(src[dst.argsort(stable=True)], torch.cat((ptr.new_zeros(1), ptr)))

    def neighbor_mean(self, values):
        return _SymmetricMean.apply(values, self.neighbors, self.row_ptr)
