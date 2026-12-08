"""Filter enjade search pages and emit exact VT/EE responses without a pair queue."""

import cutlass
from cutlass import cute
from cutlass.utils import SmemAllocator
from cuda.bindings import driver

from enjade.common import runtime as gpu
from enjade.common.fields import Field
from enjade.common.views import leading_slice, local_arrays
from enjade.contact.contact_area import _emit_pair
from enjade.contact.dat_search import _page_pair, _primary_vertex, _separated
from enjade.contact.geometry import local_pair_radius


@cute.kernel
def _filter_emit(integers: cute.Tensor, positions: cute.Tensor, scalars: cute.Tensor,
                 settings: cute.Tensor, canonical: cute.Tensor, pages: cute.Tensor,
                 state: cute.Tensor, control: cute.Tensor, motion: cute.Tensor,
                 keys: cute.Tensor, history: cute.Tensor, geometry: cute.Tensor,
                 heads: cute.Tensor, body_anchor: cute.Tensor, status: cute.Tensor,
                 triangles: cutlass.Int32, predict: cutlass.Int32):
    block, world = cute.arch.block_idx()[:2]
    lane = cute.arch.thread_idx()[0]
    layout = leading_slice(integers, world)
    primary_xyz = SmemAllocator().allocate_tensor(
        cutlass.Float32, cute.make_ordered_layout((8, 3, 3), order=(2, 1, 0))
    )
    if block == 0 and lane == 0:
        control[world, 1] = state[world, 2]
    end = state[world, 1]
    for base in cutlass.range(block * 8, end, cute.arch.grid_dim()[0] * 8):
        if lane < 8 and base + lane < end and pages[world, base + lane, 2] > 0:
            primary = pages[world, base + lane, 1]
            for h in cutlass.range_constexpr(3):
                if primary < triangles or h < 2:
                    vertex = _primary_vertex(layout, primary, triangles, h)
                    for k in cutlass.range_constexpr(3):
                        primary_xyz[lane, h, k] = positions[world, vertex, k]
        cute.arch.sync_threads()
        group = lane // 16
        page = base + group
        if page < end and lane % 16 < pages[world, page, 2]:
            primary = pages[world, page, 1]
            entry = page * 16 + lane % 16
            secondary = canonical[world, entry, 3]
            kind, left, right = _page_pair(primary, secondary, triangles)
            axis, = local_arrays(1, (3,), cutlass.Float32)
            values, = local_arrays(1, (4,), cutlass.Float32)
            scale = cutlass.Float32(1.0)
            for k in cutlass.range_constexpr(3):
                raw_axis = canonical[world, entry, k].bitcast(cutlass.Float32)
                axis[k] = raw_axis if abs(raw_axis) < cutlass.Float32(float("inf")) else 0.0
            for h in cutlass.range_constexpr(4):
                values[h] = 0.0
                for k in cutlass.range_constexpr(3):
                    coord = cutlass.Float32(0.0)
                    if kind == 0:
                        if h == 0:
                            coord = positions[world, secondary, k]
                        else:
                            coord = primary_xyz[group, h - 1, k]
                    else:
                        if h < 2:
                            coord = primary_xyz[group, h, k]
                        else:
                            vertex = layout[layout[Field.surface_edge_indices] + 4 * secondary + h]
                            coord = positions[world, vertex, k]
                    values[h] += coord * axis[k]
                    scale = max(scale, abs(coord))
            radius = local_pair_radius(kind, left, right, layout, motion, world,
                                       settings[world, 1], analytic=False)
            if predict != 0 or not _separated(kind, values, axis, scale, radius, 0.0):
                _emit_pair(kind, left, right, world, False, cutlass.Int32(1),
                           arg_body_anchor=body_anchor, arg_history_data=history,
                           arg_history_keys=keys, arg_history_response_geometry=geometry,
                           arg_history_response_heads=heads, arg_integration_integers=integers,
                           arg_integration_positions=positions, arg_integration_scalars=scalars,
                           arg_integration_settings=settings, arg_integration_status=status)
        cute.arch.sync_threads()


@cute.jit
def _launch(integers: cute.Tensor, positions: cute.Tensor, scalars: cute.Tensor,
            settings: cute.Tensor, canonical: cute.Tensor, pages: cute.Tensor,
            state: cute.Tensor, control: cute.Tensor, motion: cute.Tensor,
            keys: cute.Tensor, history: cute.Tensor, geometry: cute.Tensor,
            heads: cute.Tensor, body_anchor: cute.Tensor, status: cute.Tensor,
            triangles: cutlass.Int32, predict: cutlass.Int32, blocks: cutlass.Int32,
            stream: driver.CUstream):
    _filter_emit(integers, positions, scalars, settings, canonical, pages, state, control, motion,
                 keys, history, geometry, heads, body_anchor, status, triangles, predict).launch(
                     grid=[blocks, cute.size(state, mode=[0]), 1], block=[128, 1, 1], stream=stream)


def bind_fused_contacts(owners):
    bindings = {}
    compiled = None
    for owner in owners:
        world = owner.integration
        builder = owner.dat.search_builder
        if builder is None or builder.pages.world.model.analytic_collision:
            raise ValueError("Fused contacts require a nonanalytic VT/EE cloth search")
        pages = builder.pages
        history = owner.contact.history
        body_anchor = owner.contact.body.anchor
        tensors = (
            (world.integers, 1), (world.positions, 2), (world.scalars, 1), (world.settings, 1),
            (pages.Canonical, 2), (pages.Pages, 2), (pages.State, 1), (pages.control, 1),
            (pages.search_motion, 1), (history.keys, 2), (history.data, 2),
            (history.response_geometry, 2), (history.response_heads, 1), (body_anchor, 2),
            (world.status, 1),
        )
        arguments = tuple(tensor.as_cute(axis) for tensor, axis in tensors) + (
            cutlass.Int32(pages.triangles), cutlass.Int32(builder.predict), cutlass.Int32(64),
        )
        if compiled is None:
            compiled = cute.compile(_launch, *arguments, driver.CUstream(0))

        def run(arguments=arguments):
            compiled(*arguments, driver.CUstream(gpu.current_stream().cuda_stream))

        bindings[owner] = run
    return bindings
