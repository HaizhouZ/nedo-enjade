"""Optional bridge to enjade's CuTe frictionless normal response."""
from functools import lru_cache

import cutlass
from cutlass import Float32, Int32, cute
from cuda.bindings import driver
from enjade.contact.response import normal_complementarity, normal_response
import torch


@cute.kernel
def _rows(gap: cute.Tensor, history: cute.Tensor, compliance: cute.Tensor,
          width: cute.Tensor, output: cute.Tensor, count: Int32):
    lane, _, _ = cute.arch.thread_idx()
    block, _, _ = cute.arch.block_idx()
    i = block * 128 + lane
    if i < count:
        old = max(history[i], Float32(0))
        c = compliance[i]
        f, k = normal_response(-gap[i], old, c, Int32(2), width[i])
        row = cute.make_rmem_tensor(cute.make_layout((6,)), Float32)
        shifted_gap = gap[i] + min(width[i], Float32(0.01) * c * old)
        normal_complementarity(shifted_gap, old, c, True, row)
        output[3 * i] = f
        output[3 * i + 1] = k
        output[3 * i + 2] = row[2]


@cute.jit
def _launch(gap: cute.Tensor, history: cute.Tensor, compliance: cute.Tensor,
            width: cute.Tensor, output: cute.Tensor, count: Int32, stream: driver.CUstream):
    _rows(gap, history, compliance, width, output, count).launch(
        grid=[cute.ceil_div(count, 128), 1, 1], block=[128, 1, 1], stream=stream,
    )


@lru_cache(maxsize=None)
def _compiled(device):
    tensor = cute.runtime.make_fake_compact_tensor(Float32, (cute.sym_int(),))
    output = cute.runtime.make_fake_compact_tensor(Float32, (cute.sym_int(),))
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    with torch.cuda.device(device):
        return cute.compile(_launch, tensor, tensor, tensor, tensor, output, Int32(1), stream,
                            options="--enable-tvm-ffi")


@torch.no_grad()
def evaluate_normal(gap, history, compliance, soft_width):
    """Return the frozen force, stiffness and FB residual for positive compliance."""
    gap, history, compliance, soft_width = (
        tensor.contiguous().view(-1) for tensor in (gap, history, compliance, soft_width)
    )
    output = gap.new_empty((gap.numel(), 3))
    if gap.numel():
        _compiled(gap.device)(gap, history, compliance, soft_width, output.view(-1), gap.numel())
    return output.unbind(-1)


def plane_quadratic(normal_step, force, stiffness):
    """Frozen frictionless plane contribution to the local objective."""
    return (-force * normal_step + 0.5 * stiffness * normal_step.square()).sum()


@torch.no_grad()
def recover_plane_force(normal_step, force, stiffness):
    """Normal-only plane recovery with the optional damping term disabled."""
    return (force - stiffness * normal_step).clamp_min(0)
