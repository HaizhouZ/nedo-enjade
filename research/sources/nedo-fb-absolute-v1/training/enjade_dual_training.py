"""Use NeDO as the trial update in enjade's native cloth timestep."""

import cutlass
from cutlass import cute
from cuda.bindings import driver

import torch

from enjade.aot.backend import set_conditional
from enjade.common import runtime as gpu
from enjade.common.fields import Field

from training.enjade_cloth_gradient import ClothGradient, refresh_cloth_force


@cute.kernel
def _gate(value: cute.Tensor, expected: cutlass.Int32, handle: cutlass.Int64):
    set_conditional(cutlass.Uint64(handle), cutlass.Uint32(value[0] == expected))


@cute.jit
def _launch_gate(value: cute.Tensor, expected: cutlass.Int32, handle: cutlass.Int64, stream: driver.CUstream):
    _gate(value, expected, handle).launch(grid=[1, 1, 1], block=[1, 1, 1], stream=stream)


_COMPILED_GATE = None


class NativeDualTraining(ClothGradient):
    def __init__(self, owners, *, energy_diagonal=False, quadratic=False):
        self.quadratic = quadratic
        super().__init__(owners, energy_diagonal=energy_diagonal)
        self.anchors = [torch.from_dlpack(owner.integration.anchor).view(-1, 3) for owner in owners]
        self.trials = [torch.from_dlpack(owner.integration.trial).view(-1, 3) for owner in owners]
        self.soft_steps = [torch.from_dlpack(owner.assembly.data.soft_result) for owner in owners]
        # Native recovery reads the solver vector, while TRIAL reads the geometry displacement.
        self.solver_steps = [torch.from_dlpack(owner.assembly.data.displacement).view(-1, 3)
                             for owner in owners]
        self.flags = {}
        self.enabled = []
        global _COMPILED_GATE
        self.baseline_rhs = [torch.from_dlpack(owner.assembly.data.rhs).view(-1, 3) for owner in owners]
        self.baseline_curvature = [
            torch.from_dlpack(owner.assembly.data.inverse)[:, 3:6].view(-1, 3, 3)
            .diagonal(dim1=-1, dim2=-2)
            for owner in owners
        ]
        for owner in owners:
            enabled = gpu.zeros((1,), dtype=gpu.int32, device=owner.integration.positions.device)
            status = owner.integration.status[0, 2:3]
            if _COMPILED_GATE is None:
                _COMPILED_GATE = cute.compile(
                    _launch_gate, enabled.as_cute(0), cutlass.Int32(1), cutlass.Int64(0), driver.CUstream(0)
                )
            self.flags[owner] = (
                (enabled, 1, gpu.Stream()), (status, 0, gpu.Stream())
            )
            self.enabled.append(torch.from_dlpack(enabled).view(()))

    def _when(self, flag, callback):
        value, expected, branch = flag
        if not gpu.is_current_stream_capturing():
            if value.item() == expected:
                callback()
            return

        def set_gate(handle):
            _COMPILED_GATE(value.as_cute(0), cutlass.Int32(expected), cutlass.Int64(handle),
                               driver.CUstream(gpu.current_stream().cuda_stream))

        with gpu.conditional(gpu.ConditionalMode.IF, branch, set_gate):
            callback()

    def prepare(self, owner):
        owner.integration.status[:, 2:].zero_()
        owner.contact.history.order_rank.fill_(-1)
        owner.begin_frame()
        self._when(self.flags[owner][1], lambda: self.evaluate_native(owner, first=1))

    def evaluate_native(self, owner, *, first, refresh=True):
        if self.quadratic:
            if refresh:
                owner.refresh_outer(first)
            owner.assemble_outer(first)
            return
        # Preserve the native anchor contact refresh and the dynamics trial binding.
        if refresh:
            refresh_cloth_force(owner, first)
        owner.assembly.data.diagnostic.zero_()
        owner.assembly.prepare_bulk()
        for evaluate in owner.contact.response_calls[first]:
            evaluate()
        self.force[owner]()

    def load_proposal(self, delta, eligible):
        torch._foreach_copy_(self.enabled, list(eligible.unbind(0)))
        torch._foreach_copy_(self.soft_steps, list(delta.unbind(0)))
        torch._foreach_copy_(self.solver_steps, list(delta.unbind(0)))

    def advance(self, native_stage):
        def advance_owner(owner):
            def apply():
                owner._reset_predictor(False)
                owner.finish_outer()
                self._when(self.flags[owner][1], lambda: self.evaluate_native(owner, first=0))

            self._when(self.flags[owner][0], apply)

        native_stage(advance_owner)

    def step(self, delta, eligible, native_stage):
        previous_anchor = torch.stack(self.anchors)
        self.load_proposal(delta, eligible)
        self.advance(native_stage)
        return torch.stack(self.trials), torch.stack(self.anchors) - previous_anchor

    def prepare_pcg(self, owner):
        owner.integration.status[:, 2:].zero_()
        owner.contact.history.order_rank.fill_(-1)
        owner.begin_frame()
        self._when(self.flags[owner][1], lambda: owner.prepare_outer(1))

    def pcg_outer(self, owner):
        def solve():
            owner.solve_outer()
            self._when(self.flags[owner][1], lambda: owner.prepare_outer(0))

        self._when(self.flags[owner][1], solve)

    def collision_half_thickness(self, owners):
        owner = owners[0]
        offset = int(owner.integration.integers[0, Field.collision_thickness].item())
        n = self.anchors[0].shape[0]
        return float(owner.integration.scalars[0, offset:offset + n].numpy().max())
