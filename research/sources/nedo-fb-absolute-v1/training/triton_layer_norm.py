"""FP32 LayerNorm with shared input and affine gradient calculations."""
import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable


@triton.jit
def _partials(x, dy, weight, mean, rstd, dx, partial_weight, partial_bias,
              rows, width: tl.constexpr, tile_rows: tl.constexpr, tile_cols: tl.constexpr):
    block = tl.program_id(0)
    row = block * tile_rows + tl.arange(0, tile_rows)
    col = tl.arange(0, tile_cols)
    offset = row[:, None] * width + col[None, :]
    mask = (row[:, None] < rows) & (col[None, :] < width)
    values = tl.load(x + offset, mask, 0)
    grad = tl.load(dy + offset, mask, 0)
    center = tl.load(mean + row, row < rows, 0)
    scale = tl.load(rstd + row, row < rows, 0)
    normalized = tl.where(mask, (values - center[:, None]) * scale[:, None], 0)
    weighted = grad * tl.load(weight + col, col < width, 0)[None, :]
    grad_mean = tl.sum(weighted, axis=1) / width
    grad_projection = tl.sum(weighted * normalized, axis=1) / width
    result = (weighted - grad_mean[:, None] - normalized * grad_projection[:, None]) * scale[:, None]
    tl.store(dx + offset, result, mask)
    tl.store(partial_weight + block * width + col, tl.sum(grad * normalized, axis=0), col < width)
    tl.store(partial_bias + block * width + col, tl.sum(grad, axis=0), col < width)


@triton.jit
def _reduce(partial_weight, partial_bias, weight, bias, blocks,
            width: tl.constexpr, tile_rows: tl.constexpr, tile_cols: tl.constexpr):
    col = tl.program_id(0) * tile_cols + tl.arange(0, tile_cols)
    row = tl.arange(0, tile_rows)
    dw = tl.full((tile_rows, tile_cols), 0, tl.float32)
    db = tl.full((tile_rows, tile_cols), 0, tl.float32)
    for start in range(0, blocks, tile_rows):
        offset = (start + row[:, None]) * width + col[None, :]
        mask = ((start + row[:, None]) < blocks) & (col[None, :] < width)
        dw += tl.load(partial_weight + offset, mask, 0)
        db += tl.load(partial_bias + offset, mask, 0)
    tl.store(weight + col, tl.sum(dw, axis=0), col < width)
    tl.store(bias + col, tl.sum(db, axis=0), col < width)


class _LayerNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, eps):
        output, mean, rstd = torch.native_layer_norm(x, (x.shape[-1],), weight, bias, eps)
        ctx.save_for_backward(x, weight, mean, rstd)
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        x, weight, mean, rstd = ctx.saved_tensors
        width = x.shape[-1]
        rows = x.numel() // width
        blocks = triton.cdiv(rows, 32)
        dx = torch.empty_like(x)
        partial_weight = x.new_empty((blocks, width))
        partial_bias = torch.empty_like(partial_weight)
        dw = torch.empty_like(weight)
        db = torch.empty_like(weight)
        _partials[(blocks,)](x, dy.contiguous(), weight, mean, rstd, dx, partial_weight, partial_bias,
                             rows, width, 32, triton.next_power_of_2(width), enable_fp_fusion=False)
        _reduce[(triton.cdiv(width, 8),)](partial_weight, partial_bias, dw, db, blocks, width, 128, 8)
        return dx, dw, db, None


class FusedLayerNorm(torch.nn.LayerNorm):
    def forward(self, x):
        if (
            torch.is_grad_enabled() and x.is_cuda and x.dtype == torch.float32
            and x.is_contiguous() and x.numel() and len(self.normalized_shape) == 1
            and x.shape[-1] <= 512 and self.weight is not None and self.bias is not None
            and self.weight.dtype == x.dtype and self.bias.dtype == x.dtype
        ):
            return _LayerNorm.apply(x, self.weight, self.bias, self.eps)
        return super().forward(x)


def fuse_layer_norms(network):
    layers = [(block, name) for block in network.blocks for name in ("norm1", "norm2")]
    for parent, name in [*layers, (network, "output_norm")]:
        original = getattr(parent, name)
        fused = FusedLayerNorm(original.normalized_shape, eps=original.eps, device="meta")
        fused.weight = original.weight
        fused.bias = original.bias
        setattr(parent, name, fused)
