"""Recover native contact scratch after a failing candidate."""

import cutlass
from cuda.bindings import driver
from cutlass import cute

from enjade.common import runtime as gpu


@cute.kernel
def _restore(status: cute.Tensor, heads: cute.Tensor, clean_heads: cute.Tensor,
             geometry: cute.Tensor, clean_geometry: cute.Tensor, free: cute.Tensor,
             clean_free: cute.Tensor):
    if status[0, 2] != 0:
        start = cute.arch.block_idx()[0] * 256 + cute.arch.thread_idx()[0]
        stride = cute.arch.grid_dim()[0] * 256
        for i in range(start, cute.size(geometry), stride):
            geometry[i] = clean_geometry[i]
        for i in range(start, cute.size(heads), stride):
            heads[i] = clean_heads[i]
        for i in range(start, cute.size(free), stride):
            free[i] = clean_free[i]


@cute.jit
def _launch(status: cute.Tensor, heads: cute.Tensor, clean_heads: cute.Tensor,
            geometry: cute.Tensor, clean_geometry: cute.Tensor, free: cute.Tensor,
            clean_free: cute.Tensor, stream: driver.CUstream):
    _restore(status, heads, clean_heads, geometry, clean_geometry, free, clean_free).launch(
        grid=[32, 1, 1], block=[256, 1, 1], stream=stream)


class ContactScratch:
    def __init__(self, owners):
        self.buffers = {}
        kernel = None
        for owner in owners:
            history = owner.contact.history
            plane = owner.plane.data
            work = tuple(buffer.view(-1) for buffer in (
                history.response_heads, history.response_geometry, history.free
            ))
            initial = tuple(buffer.clone() for buffer in work)
            arguments = (owner.integration.status.as_cute(1),) + tuple(
                array.as_cute(0) for pair in zip(work, initial, strict=True) for array in pair
            )
            if kernel is None:
                kernel = cute.compile(_launch, *arguments, driver.CUstream(0))
            self.buffers[owner] = work, initial, arguments, (history.control, plane.active, plane.state)
        self.restore = kernel

    def reset(self, owner, *, new_batch):
        work, initial, arguments, zeros = self.buffers[owner]
        if new_batch:
            for target, source in zip(work, initial, strict=True):
                target.copy_(source)
        else:
            # A successful response releases its hash entries and a cold
            # history never retires old slots. Failed launches can leave scratch.
            self.restore(*arguments, driver.CUstream(gpu.current_stream().cuda_stream))
        # New mesh slots initialize their complete state during publication.
        for tensor in zeros:
            tensor.zero_()
        owner.contact.history.free_count.fill_(owner.contact.history.free.shape[-1])
