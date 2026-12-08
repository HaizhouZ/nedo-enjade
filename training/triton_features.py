"""Normalize and pack the nine NeDO feature channels on the GPU."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


_TINY = tl.constexpr(1.1754943508222875e-38)


@triton.jit
def _reduce_gradient(gradient, pinned, offsets, raw, peaks, squares, counts,
                     tiles: tl.constexpr, block_size: tl.constexpr):
    tile = tl.program_id(0)
    mesh = tl.program_id(1)
    start = tl.load(offsets + mesh)
    end = tl.load(offsets + mesh + 1)
    entry = tile * block_size + tl.arange(0, block_size)
    vertex = start + entry // 3
    valid = vertex < end
    free = valid & ~tl.load(pinned + vertex, valid, other=True)
    index = 3 * start + entry
    value = tl.load(gradient + index, free, other=0)
    tl.store(raw + index, value, valid)
    peak = tl.max(tl.abs(value), axis=0)
    scaled = value / tl.where(peak > 0, peak, 1.0)
    target = mesh * tiles + tile
    tl.store(peaks + target, peak)
    tl.store(squares + target, tl.sum(scaled * scaled, axis=0))
    tl.store(counts + target, tl.sum(free.to(tl.int32), axis=0))


@triton.jit
def _write_features(raw, last_gradient, last_update, scales, pinned, offsets,
                    peaks, squares, counts, features,
                    tiles: tl.constexpr, reduction_size: tl.constexpr,
                    block_size: tl.constexpr):
    mesh = tl.program_id(1)
    part = tl.arange(0, reduction_size)
    stat = mesh * tiles + part
    partial_peak = tl.load(peaks + stat, part < tiles, other=0)
    peak = tl.max(partial_peak, axis=0)
    relative = partial_peak / tl.where(peak > 0, peak, 1.0)
    squared = tl.load(squares + stat, part < tiles, other=0)
    count = tl.sum(tl.load(counts + stat, part < tiles, other=0), axis=0)
    mean = tl.sum(squared * relative * relative, axis=0) / tl.maximum(count, 1)
    rms = tl.maximum(peak * tl.sqrt(tl.maximum(mean, _TINY)), _TINY)

    start = tl.load(offsets + mesh)
    end = tl.load(offsets + mesh + 1)
    entry = tl.program_id(0) * block_size + tl.arange(0, block_size)
    vertex = start + entry // 3
    channel = entry % 3
    valid = vertex < end
    free = valid & ~tl.load(pinned + vertex, valid, other=True)
    index = 3 * start + entry
    current = tl.load(raw + index, free, other=0)
    previous = tl.load(last_gradient + index, free, other=0)
    update = tl.load(last_update + index, free, other=0)
    scale = tl.maximum(tl.exp(tl.load(scales + 3 * mesh + channel)), _TINY)

    target = vertex * 9 + channel
    tl.store(features + target, 10.0 * libdevice.tanh((current / rms) * 0.1), valid)
    tl.store(features + target + 3, 10.0 * libdevice.tanh((previous / rms) * 0.1), valid)
    tl.store(features + target + 6, 10.0 * libdevice.tanh((update / scale) * 0.1), valid)


def _mesh_offsets(sizes, device):
    bounds = [0]
    for size in sizes:
        bounds.append(bounds[-1] + size)
    return torch.tensor(bounds, dtype=torch.int32, pin_memory=True).to(device, non_blocking=True)


@torch.no_grad()
def packed_node_features(inputs, sizes):
    gradient = torch.cat([item["gradient"][0] for item in inputs])
    pinned = torch.cat([item["pinned"] for item in inputs])
    history = [item["history"] for item in inputs]
    previous = torch.cat([item.last_gradient[0] for item in history])
    updates = torch.cat([item.last_update[0] for item in history])
    scales = torch.cat([item.log_scale.reshape(3) for item in history])
    offsets = _mesh_offsets(sizes, gradient.device)
    block = 256
    tiles = triton.cdiv(3 * max(sizes), block)
    peaks = gradient.new_empty((len(sizes), tiles))
    squares = torch.empty_like(peaks)
    counts = torch.empty_like(peaks, dtype=torch.int32)
    raw = torch.empty_like(gradient)
    features = gradient.new_empty((gradient.shape[0], 9))
    grid = (tiles, len(sizes))
    _reduce_gradient[grid](gradient, pinned, offsets, raw, peaks, squares, counts, tiles, block)
    _write_features[grid](raw, previous, updates, scales, pinned, offsets, peaks, squares, counts,
                          features, tiles, triton.next_power_of_2(tiles), block)
    return features, [part.unsqueeze(0) for part in raw.split(sizes)]


@triton.jit
def _reduce_proposals(positions, gradient, offsets, sums, checks,
                      tiles: tl.constexpr, block_size: tl.constexpr):
    tile = tl.program_id(0)
    mesh = tl.program_id(1)
    start = 3 * tl.load(offsets + mesh)
    end = 3 * tl.load(offsets + mesh + 1)
    index = start + tile * block_size + tl.arange(0, block_size)
    position = tl.load(positions + index, index < end, other=0)
    value = tl.load(gradient + index, index < end, other=0)
    target = mesh * tiles + tile
    tl.store(sums + target, tl.sum(value * value, axis=0))
    tl.store(checks + target, tl.min((tl.abs(position) < float("inf")).to(tl.int32), axis=0))


@triton.jit
def _write_proposal_gradients(gradient, offsets, sums, checks, output, validity,
                              tiles: tl.constexpr, reduction_size: tl.constexpr,
                              block_size: tl.constexpr):
    tile = tl.program_id(0)
    mesh = tl.program_id(1)
    start = 3 * tl.load(offsets + mesh)
    end = 3 * tl.load(offsets + mesh + 1)
    parts = tl.arange(0, reduction_size)
    stats = mesh * tiles + parts
    square_sum = tl.sum(tl.load(sums + stats, parts < tiles, other=0), axis=0)
    rms = tl.maximum(tl.sqrt(square_sum / (end - start)), 1.0e-12,
                     propagate_nan=tl.PropagateNan.ALL)
    if tile == 0:
        finite = tl.min(tl.load(checks + stats, parts < tiles, other=1), axis=0)
        tl.store(validity + mesh, (finite != 0) & (tl.abs(rms) < float("inf")))
    index = start + tile * block_size + tl.arange(0, block_size)
    value = tl.load(gradient + index, index < end, other=0)
    tl.store(output + index, value / rms, index < end)


@torch.no_grad()
def normalize_proposal_gradients(proposals, measure):
    results, gradients = zip(*proposals)
    sizes = [len(gradient) for gradient in gradients]
    positions = torch.cat([item.positions for item in results])
    gradient = torch.cat(gradients)
    offsets = _mesh_offsets(sizes, gradient.device)
    block = 256
    tiles = triton.cdiv(3 * max(sizes), block)
    sums = gradient.new_empty((len(sizes), tiles))
    checks = torch.empty_like(sums, dtype=torch.int32)
    output = torch.empty_like(gradient)
    validity = torch.empty(len(sizes), dtype=torch.bool, device=gradient.device)
    grid = (tiles, len(sizes))
    _reduce_proposals[grid](positions, gradient, offsets, sums, checks, tiles, block)
    _write_proposal_gradients[grid](gradient, offsets, sums, checks, output, validity,
                                   tiles, triton.next_power_of_2(tiles), block)
    if measure:
        validity = validity & torch.isfinite(torch.stack([item.energy for item in results]))
    return output.split(sizes), validity
