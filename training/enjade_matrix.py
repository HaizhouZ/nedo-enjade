"""Apply enjade's frozen cloth BSR system to a candidate primal update."""
from functools import lru_cache

import cutlass
from cutlass import Int32, cute
from cuda.bindings import driver
from enjade.common.math import packed_read
import torch


@cute.kernel
def _action(rows: cute.Tensor, metadata: cute.Tensor, coefficients: cute.Tensor,
            inverse: cute.Tensor, vector: cute.Tensor, result: cute.Tensor, enabled: cute.Tensor, count: Int32):
    lane, _, _ = cute.arch.thread_idx()
    block, _, _ = cute.arch.block_idx()
    row = block * 128 + lane
    if row < count:
        vertex, component = row // 3, row % 3
        value = cutlass.Float32(0)
        # A failed native assembly can leave partially written sparse rows.
        # Predicate the loads themselves, before following any column reference.
        if enabled[0] != 0:
            for slot in range(rows[4 * vertex], rows[4 * vertex + 1]):
                column, reference = metadata[slot, 0], metadata[slot, 1]
                for axis in cutlass.range_constexpr(3):
                    value += packed_read(coefficients, reference, component, axis) * vector[3 * column + axis]
            for axis in cutlass.range_constexpr(3):
                value += inverse[row, 3 + axis] * vector[3 * vertex + axis]
        result[row] = value


@cute.jit
def _launch(rows: cute.Tensor, metadata: cute.Tensor, coefficients: cute.Tensor,
            inverse: cute.Tensor, vector: cute.Tensor, result: cute.Tensor, enabled: cute.Tensor, count: Int32,
            stream: driver.CUstream):
    _action(rows, metadata, coefficients, inverse, vector, result, enabled, count).launch(
        grid=[cute.ceil_div(count, 128), 1, 1], block=[128, 1, 1], stream=stream,
    )


@lru_cache(maxsize=None)
def _compiled(device, index_width, inverse_width):
    def fake(dtype, width=None):
        shape = (cute.sym_int(),) if width is None else (cute.sym_int(), width)
        return cute.runtime.make_fake_compact_tensor(dtype, shape, stride_order=(1, 0) if width else None)

    with torch.cuda.device(device):
        return cute.compile(
            _launch, fake(Int32), fake(Int32, index_width), fake(cutlass.Float32),
            fake(cutlass.Float32, inverse_width), fake(cutlass.Float32), fake(cutlass.Float32),
            fake(Int32), Int32(3), cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True), options="--enable-tvm-ffi",
        )


@torch.no_grad()
def apply_cloth_matrix(assembly, step):
    return apply_cloth_matrix_views(cloth_matrix_views(assembly), step)


def cloth_matrix_views(assembly):
    return tuple(
        torch.from_dlpack(getattr(assembly, name)) for name in ("rows", "metadata", "coefficients", "inverse")
    )


@torch.no_grad()
def apply_cloth_matrix_views(views, step, enabled=None):
    rows, metadata, coefficients, inverse = views
    vector = step.contiguous().view(-1)
    result = torch.empty_like(vector)
    if enabled is None:
        enabled = torch.ones(1, device=step.device, dtype=torch.int32)
    _compiled(step.device, metadata.shape[1], inverse.shape[1])(
        rows, metadata, coefficients, inverse, vector, result, enabled, vector.numel(),
    )
    return result.view_as(step)
