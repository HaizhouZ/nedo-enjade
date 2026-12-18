"""Per-example parameter VJPs for the NeDO graph. All examples share parameter storage."""
import torch
import torch.nn.functional as F
from nedo.nn.network import node_features, MIN_LOG_SCALE
from nedo.state import History


def sample_step(net, grad, history, mask, graph):
    features, raw = node_features(gradient=grad, history=history, pinned=mask)
    batch = len(grad)
    # Leaves share current optimizer weights. Autograd keeps the batch dimension
    # through weight and bias reductions, including the two paths into the trunk.
    leaves = {p: p.detach().expand(batch, *p.shape).requires_grad_() for p in net.parameters()}

    def linear(layer, x):
        return torch.baddbmm(leaves[layer.bias][:, None], x, leaves[layer.weight].transpose(1, 2))

    def norm(layer, x):
        x = F.layer_norm(x, layer.normalized_shape, eps=layer.eps)
        return torch.addcmul(leaves[layer.bias][:, None], x, leaves[layer.weight][:, None])

    def mlp(layers, x):
        return linear(layers[2], layers[1](linear(layers[0], x)))

    h = mlp(net.input_encoder, features)
    for block in net.blocks:
        x = norm(block.norm1, h)
        mean = graph.neighbor_mean(x.flatten(0, 1)).reshape_as(h)
        h = h + linear(block.projection, mean)
        h = h + mlp(block.mlp, norm(block.norm2, h))
    z = norm(net.output_norm, h)
    direction = torch.tanh(mlp(net.direction_head, z))
    ctrl = 2 * torch.tanh(mlp(net.scale_head, z.mean(dim=1, keepdim=True)) / 2) - 1
    log_scale = (history.log_scale + ctrl).clamp_min(MIN_LOG_SCALE)
    dx = log_scale.exp() * direction
    return dx, History(raw, dx, log_scale), tuple(leaves.values())


def parameter_rows(dx, leaves, seed):
    grads = torch.autograd.grad(dx, leaves, grad_outputs=seed)
    return torch.cat([g.flatten(1) for g in grads], dim=1)


def reduce_rows(rows, valid):
    # Scale first to avoid overflow of the sum of squares in extreme contact states.
    rows = torch.where(valid[:, None], rows, 0.)
    peak = rows.abs().amax(dim=1, keepdim=True)
    scaled = rows / torch.where(peak > 0, peak, 1.)
    length = scaled.norm(dim=1, keepdim=True)
    unit = scaled / torch.where(length > 0, length, 1.)
    mean = unit.sum(0) / valid.sum().clamp_min(1)
    return mean, (peak * length).flatten(), unit


def backward_unit(dx, leaves, seed, valid, params):
    rows = parameter_rows(dx, leaves, seed)
    mean, raw, unit = reduce_rows(rows, valid)
    # GraphedOptimizers divides in place by its fixed batch size before stepping.
    summed = mean * len(valid)
    chunks = summed.split([p.numel() for p in params])
    torch._foreach_copy_([p.grad for p in params], [g.view_as(p) for p, g in zip(params, chunks)])
    return torch.stack((raw.max(), unit.norm(dim=1).amax(), mean.norm()))
