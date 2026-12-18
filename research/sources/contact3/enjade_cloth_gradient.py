"""Evaluate enjade cloth forces without global matrix assembly."""

from typing import Optional

from collections import OrderedDict

import cutlass
from cuda.bindings import driver
from cutlass import cute

import torch

from enjade.assembly.bsr.runtime import plane_axis_response
from enjade.common import runtime as gpu
from enjade.common.fields import Field
from enjade.common.math import sym_index
from enjade.model.data import TransitionPhase


@cute.kernel
def _bulk(offsets: cute.Tensor, incidence: cute.Tensor, forces: cute.Tensor,
          integers: cute.Tensor, scalars: cute.Tensor, positions: cute.Tensor,
          plane_table: cute.Tensor, plane_active: cute.Tensor, plane_state: cute.Tensor,
          plane_tangent: cute.Tensor, plane_compliance: cute.Tensor, output: cute.Tensor,
          bulk_diagonal: cute.Tensor, curvature: Optional[cute.Tensor]):
    vertex = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    if vertex < cute.size(positions, mode=[1]):
        value = cute.make_rmem_tensor((3,), cutlass.Float32)
        value.fill(0.)
        diagonal = cute.make_rmem_tensor((3,), cutlass.Float32)
        plane_force = cute.make_rmem_tensor((1,), cutlass.Float32)
        for at in range(offsets[vertex], offsets[vertex + 1]):
            code = incidence[at]
            element, corner = code // 4, code % 4
            for axis in cutlass.range_constexpr(3):
                value[axis] += forces[3 * corner + axis, element]
        dt = scalars[0, integers[0, Field.dt]]
        mass = scalars[0, integers[0, Field.particle_mass] + vertex] / (dt * dt)
        inertia = integers[0, Field.inertia] + 3 * vertex
        isotropic = cutlass.Float32(0.)
        for j in cutlass.range_constexpr(3):
            isotropic += bulk_diagonal[0, 3 * vertex + j] / 3.
        for axis in cutlass.range_constexpr(3):
            diagonal.fill(0.)
            plane_axis_response(integers, scalars, positions, plane_table, plane_active,
                                plane_state, plane_tangent, plane_compliance,
                                vertex, axis, diagonal, plane_force)
            output[vertex, axis] = value[axis] + plane_force[0] + mass * (
                scalars[0, inertia + axis] - positions[0, vertex, axis]
            )
            if cutlass.const_expr(curvature is not None):
                for j in cutlass.range_constexpr(3):
                    if cutlass.const_expr(j >= axis):
                        curvature[vertex, sym_index(axis,j,3)] = diagonal[j] + (isotropic if cutlass.const_expr(j==axis) else 0.)



@cute.kernel
def _contacts(status: cute.Tensor, rows: cute.Tensor, inputs: cute.Tensor, output: cute.Tensor,
              curvature: Optional[cute.Tensor]):
    first = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
    for row in range(first, min(status[0, 1], cute.size(rows, mode=[1])), cute.arch.grid_dim()[0] * 128):
        slot = rows[0, row]
        if slot >= cute.size(inputs, mode=[1]):
            cute.arch.atomic_or(status.iterator + 2 * cute.get(status.stride, mode=[1]), cutlass.Int32(16))
        elif slot >= 0:
            for corner in cutlass.range_constexpr(4):
                vertex = inputs[0, slot, corner].bitcast(cutlass.Int32)
                weight = inputs[0, slot, 4 + corner]
                if vertex >= cute.size(output, mode=[0]) and weight != 0:
                    cute.arch.atomic_or(status.iterator + 2 * cute.get(status.stride, mode=[1]), cutlass.Int32(16))
                elif vertex >= 0 and weight != 0:
                    for i in cutlass.range_constexpr(3):
                        offset = vertex * cute.get(output.stride, mode=[0]) + i
                        cute.arch.atomic_add(output.iterator + offset, weight * inputs[0, slot, 8 + i])
                    if cutlass.const_expr(curvature is not None):
                        for j in cutlass.range_constexpr(6):
                            cute.arch.atomic_add(curvature.iterator + 6*vertex+j,weight*weight*inputs[0,slot,11+j])


@cute.jit
def _launch(offsets: cute.Tensor, incidence: cute.Tensor, forces: cute.Tensor,
            integers: cute.Tensor, scalars: cute.Tensor, positions: cute.Tensor,
            plane_table: cute.Tensor, plane_active: cute.Tensor, plane_state: cute.Tensor,
            plane_tangent: cute.Tensor, plane_compliance: cute.Tensor, status: cute.Tensor,
            rows: cute.Tensor, inputs: cute.Tensor, output: cute.Tensor,
            bulk_diagonal: cute.Tensor, curvature: Optional[cute.Tensor], stream: driver.CUstream):
    _bulk(offsets, incidence, forces, integers, scalars, positions, plane_table,
          plane_active, plane_state, plane_tangent, plane_compliance, output, bulk_diagonal, curvature).launch(
              grid=[cute.ceil_div(cute.size(positions, mode=[1]), 128), 1, 1],
              block=[128, 1, 1], stream=stream)
    _contacts(status, rows, inputs, output, curvature).launch(grid=[64, 1, 1], block=[128, 1, 1], stream=stream)


_FORCE_KERNELS = OrderedDict()


def refresh_cloth_force(owner, first):
    """Refresh native unweighted contact slots and publish trial geometry."""
    if owner.contact.area_enabled:
        raise ValueError("Direct cloth force refresh requires unweighted contacts")
    refresh = ((owner.dat.empty_refresh,) if owner.dat.empty_refresh is not None
               else owner.contact.refresh_calls[first])
    for stage in refresh:
        stage()
    # The matrix-free recovery and force kernels address contacts by slot.
    # Per-vertex BSR row indexing is only needed by matrix assembly.
    for stage in owner.states[TransitionPhase.TRIAL_BIND]:
        stage()


class ClothGradient:
    def __init__(self, owners, *, fused_contact_filter=False, energy_diagonal=False):
        self.force = {}
        self.outputs = {}
        self.energy_diagonals = []
        self.fused_contact_filter = fused_contact_filter
        if fused_contact_filter:
            from training.enjade_fused_contact import bind_fused_contacts

            self.fused_contacts = bind_fused_contacts(owners)
        self.refresh_calls = {}
        for owner in owners:
            refresh = owner.contact.refresh_calls[1]
            if fused_contact_filter:
                clear, persistent, _, publish, retire, birth = refresh
                refresh = (clear, persistent, self.fused_contacts[owner], publish, retire, birth)
            self.refresh_calls[owner] = refresh
            assembly = owner.assembly
            if assembly.tetrahedral or owner.contact.area_enabled:
                raise ValueError("Direct force evaluation supports shell cloth with unweighted contacts")
            world = owner.integration
            plane = owner.plane.data
            output = gpu.empty((world.positions.shape[1], 3), device=world.positions.device)
            self.outputs[owner] = torch.from_dlpack(output)
            curvature = None
            if energy_diagonal:
                curvature = gpu.empty((world.positions.shape[1],6),device=world.positions.device)
                self.energy_diagonals.append(torch.from_dlpack(curvature))
            tensors = (
                (assembly.material.offsets, 0), (assembly.material.incidence, 0), (assembly.data.forces, 1),
                (world.integers, 1), (world.scalars, 1), (world.positions, 2),
                (plane.table, 2), (plane.active, 2), (plane.state, 3),
                (plane.tangent_compliance, 3), (plane.compliance, 2), (world.status, 1),
                (owner.contact.history.rows, 1), (assembly.contact_inputs, 2), (output, 1),
                (assembly.data.bulk_diagonal, 1),
            )
            arguments = tuple(tensor.as_cute(axis) for tensor, axis in tensors) + (
                curvature.as_cute(1) if curvature is not None else None,
            )
            signature = (energy_diagonal, tuple((tuple(tensor.shape), tuple(tensor.strides),
                                                str(tensor.dtype), axis) for tensor, axis in tensors))
            kernel = _FORCE_KERNELS.get(signature)
            if kernel is None:
                kernel = cute.compile(_launch, *arguments, driver.CUstream(0))
                _FORCE_KERNELS[signature] = kernel
                if len(_FORCE_KERNELS) > 16:
                    _FORCE_KERNELS.popitem(last=False)
            else:
                _FORCE_KERNELS.move_to_end(signature)

            def launch(arguments=arguments, kernel=kernel):
                kernel(*arguments, driver.CUstream(gpu.current_stream().cuda_stream))

            self.force[owner] = launch

    def prepare(self, owner):
        owner.integration.status[:, 2:].zero_()
        owner.begin_cloth_training_frame(search=False)
        self.evaluate_candidate(owner, reset_search=True)

    def evaluate_candidate(self, owner, *, reset_search=False):
        owner.integration.status[:, 2:].zero_()
        owner.integration.anchor.copy_(owner.integration.trial)
        owner.bind_anchor_search(reset_search, paged_only=self.fused_contact_filter)
        owner.plane.data.counts.zero_()
        owner.complete.anchor_complete()
        self.evaluate(owner)

    def evaluate(self, owner):
        for refresh in self.refresh_calls[owner]:
            refresh()
        for bind in owner.states[TransitionPhase.TRIAL_BIND]:
            bind()
        owner.assembly.data.diagnostic.zero_()
        owner.assembly.prepare_bulk()
        for evaluate in owner.contact.response_calls[1]:
            evaluate()
        self.force[owner]()
        owner._reset_predictor(False)
