"""Batched CuTe DSL cloth self-contact gradients."""
from functools import lru_cache
import cutlass
from cutlass import Float32, Int32
from cutlass import cute
from cuda.bindings import driver
import torch


@cute.jit
def _array(address, dtype: cutlass.Constexpr):
    pointer = cute.make_ptr(dtype, address, cutlass.AddressSpace.gmem)
    return cute.make_tensor(pointer, cute.make_layout((2**30,)))


@cute.jit
def _load3(tensor, i):
    return tensor[3 * i], tensor[3 * i + 1], tensor[3 * i + 2]


@cute.jit
def _add(a, b):
    return a[0] + b[0], a[1] + b[1], a[2] + b[2]


@cute.jit
def _sub(a, b):
    return a[0] - b[0], a[1] - b[1], a[2] - b[2]


@cute.jit
def _mul(a, s):
    return a[0] * s, a[1] * s, a[2] * s


@cute.jit
def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@cute.jit
def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


@cute.jit
def _edge_candidate(p, a, b):
    segment = _sub(b, a)
    length_sq = _dot(segment, segment)
    t = Float32(0)
    if length_sq > 0:
        t = cute.arch.fmin(Float32(1), cute.arch.fmax(Float32(0), _dot(_sub(p, a), segment) / length_sq))
    closest = _add(a, _mul(segment, t))
    delta = _sub(p, closest)
    return closest, t, _dot(delta, delta)


@cute.jit
def _closest(p, a, b, c):
    ab, ac = _sub(b, a), _sub(c, a)
    normal = _cross(ab, ac)
    area_sq = _dot(normal, normal)
    inside = cutlass.Boolean(False)
    closest = a
    u, v, w = Float32(1), Float32(0), Float32(0)
    if area_sq > 0:
        offset = _sub(p, a)
        v = _dot(_cross(offset, ac), normal) / area_sq
        w = _dot(_cross(ab, offset), normal) / area_sq
        u = 1 - v - w
        inside = (u >= 0) & (v >= 0) & (w >= 0)
        if inside:
            closest = _add(_add(a, _mul(ab, v)), _mul(ac, w))
    if not inside:
        closest, t, best = _edge_candidate(p, a, b)
        u, v, w = 1 - t, t, Float32(0)
        other, t, distance = _edge_candidate(p, b, c)
        if distance < best:
            best = distance
            closest = other
            u, v, w = Float32(0), 1 - t, t
        other, t, distance = _edge_candidate(p, c, a)
        if distance < best:
            closest = other
            u, v, w = t, Float32(0), 1 - t
    return closest, u, v, w


@cute.jit
def _scatter(gradient, vertex, force, weight):
    for channel in cutlass.range_constexpr(3):
        cute.arch.atomic_add(gradient + 3 * vertex + channel, weight * force[channel], sem="relaxed")


@cute.jit
def _load4(pointer, i):
    return ((pointer[4 * i], pointer[4 * i + 1], pointer[4 * i + 2]), pointer[4 * i + 3])


@cute.jit
def _min3(a, b):
    return (cute.arch.fmin(a[0], b[0]), cute.arch.fmin(a[1], b[1]), cute.arch.fmin(a[2], b[2]))


@cute.jit
def _max3(a, b):
    return (cute.arch.fmax(a[0], b[0]), cute.arch.fmax(a[1], b[1]), cute.arch.fmax(a[2], b[2]))


@cute.jit
def _mag(a, b):
    scale = Float32(1)
    for dimension in cutlass.range_constexpr(3):
        scale = cute.arch.fmax(scale, cute.arch.fmax(cute.math.abs(a[dimension]),
                                                   cute.math.abs(b[dimension])))
    return scale


@cute.jit
def _length(v):
    return cute.math.sqrt(_dot(v, v))


@cute.jit
def _clamp_unit(x):
    return cute.arch.fmin(Float32(1), cute.arch.fmax(Float32(0), x))


@cute.jit
def _diff_product(a, b, c, d):
    cd = c * d
    return cute.math.fma(a, b, -cd) + cute.math.fma(-c, d, cd)


@cute.jit
def _segment_parameters(p, q, r, s, epsilon):
    d0, d1, offset = _sub(q, p), _sub(s, r), _sub(p, r)
    a, e, f = _dot(d0, d0), _dot(d1, d1), _dot(d1, offset)
    u, v = Float32(0), Float32(0)
    if a <= epsilon:
        if e > epsilon:
            v = _clamp_unit(f / e)
    elif e <= epsilon:
        u = _clamp_unit(-_dot(d0, offset) / a)
    else:
        b, c = _dot(d0, d1), _dot(d0, offset)
        denom = _diff_product(a, e, b, b)
        if denom > 0:
            u = _clamp_unit(_diff_product(b, f, c, e) / denom)
        v = (b * u + f) / e
        if v < 0:
            u, v = _clamp_unit(-c / a), Float32(0)
        elif v > 1:
            u, v = _clamp_unit((b - c) / a), Float32(1)
    return u, v


@cute.jit
def _contact(separation, ids, weights, x, current, radius, stiffness, friction, epsilon, gradient, energy):
    distance = _length(separation)
    if (distance > 0.0) & (distance < radius):
        penetration = radius - distance
        load = stiffness * (penetration / radius) * penetration
        normal = _mul(separation, 1.0 / distance)
        relative = _mul(_sub(_load3(x, ids[0]), _load3(current, ids[0])), weights[0])
        for j in cutlass.range_constexpr(1, 4):
            relative = _add(relative, _mul(_sub(_load3(x, ids[j]), _load3(current, ids[j])), weights[j]))
        tangent = _sub(relative, _mul(normal, _dot(relative, normal)))
        length = _length(tangent)
        force = _mul(normal, -load)
        if length > 0.0:
            ratio = cute.arch.fmin(length / epsilon, Float32(1))
            slip = _mul(tangent, (friction * load * ratio * (2.0 - ratio)) / length)
            force = _add(force, _sub(slip, _mul(normal, _dot(slip, normal))))
        if energy != 0:
            values = cute.make_ptr(Float32, energy, cutlass.AddressSpace.gmem)
            slip_work = friction * load * (length - epsilon / 3.0)
            if length < epsilon:
                ratio = length / epsilon
                slip_work = friction * load * length * ratio * (1.0 - ratio / 3.0)
            cute.arch.atomic_add(values + 6, load * penetration / 3.0, sem="relaxed")
            cute.arch.atomic_add(values + 7, slip_work, sem="relaxed")
        for j in cutlass.range_constexpr(4):
            _scatter(gradient, ids[j], force, weights[j])


@cute.kernel
def _spheres(descriptors: cute.Tensor, threads: cutlass.Constexpr):
    tx, _, _ = cute.arch.thread_idx()
    block, mesh, kind = cute.arch.block_idx()
    item = block * threads + tx
    base = mesh * 16
    x = _array(descriptors[base], Float32)
    if kind == 0:
        if item < descriptors[base + 11]:
            faces = _array(descriptors[base + 2], Int32)
            sphere = _array(descriptors[base + 9], Float32)
            a = _load3(x, faces[3 * item])
            b = _load3(x, faces[3 * item + 1])
            c = _load3(x, faces[3 * item + 2])
            low, high = _min3(a, _min3(b, c)), _max3(a, _max3(b, c))
            center = _mul(_add(low, high), Float32(0.5))
            r = cute.arch.fmax(_length(_sub(a, center)), cute.arch.fmax(
                _length(_sub(b, center)), _length(_sub(c, center))))
            for axis in cutlass.range_constexpr(3):
                sphere[4 * item + axis] = center[axis]
            sphere[4 * item + 3] = r + 1e-5 * _mag(low, high)
    else:
        if item < descriptors[base + 12]:
            edges = _array(descriptors[base + 3], Int32)
            sphere = _array(descriptors[base + 10], Float32)
            a, b = _load3(x, edges[2 * item]), _load3(x, edges[2 * item + 1])
            center = _mul(_add(a, b), Float32(0.5))
            r = 0.5 * _length(_sub(b, a))
            for axis in cutlass.range_constexpr(3):
                sphere[4 * item + axis] = center[axis]
            sphere[4 * item + 3] = r + 1e-5 * _mag(a, b)


@cute.kernel
def _pairs(descriptors: cute.Tensor, settings: cute.Tensor, threads: cutlass.Constexpr):
    tx, _, _ = cute.arch.thread_idx()
    block, mesh, kind = cute.arch.block_idx()
    pair = block * threads + tx
    row, props = 16 * mesh, 5 * mesh
    if pair < descriptors[row + 13 + kind]:
        x = _array(descriptors[row], Float32)
        current = _array(descriptors[row + 1], Float32)
        gradient = cute.make_ptr(Float32, descriptors[row + 8], cutlass.AddressSpace.gmem)
        radius, stiffness, friction = settings[props], settings[props + 1], settings[props + 2]
        epsilon = settings[props + 3]
        if kind == 0:
            vertices = _array(descriptors[row + 4], Int32)
            face_ids = _array(descriptors[row + 5], Int32)
            spheres = _array(descriptors[row + 9], Float32)
            vertex, face = vertices[pair], face_ids[pair]
            p = _load3(x, vertex)
            center, r = _load4(spheres, face)
            gap = _sub(p, center)
            if _dot(gap, gap) <= (r + radius) * (r + radius):
                faces = _array(descriptors[row + 2], Int32)
                a_id, b_id, c_id = faces[3 * face], faces[3 * face + 1], faces[3 * face + 2]
                near, u, v, w = _closest(p, _load3(x, a_id), _load3(x, b_id), _load3(x, c_id))
                _contact(_sub(p, near), (vertex, a_id, b_id, c_id), (Float32(1), -u, -v, -w),
                         x, current, radius, stiffness, friction, epsilon, gradient, descriptors[row + 15])
        else:
            first_ids = _array(descriptors[row + 6], Int32)
            second_ids = _array(descriptors[row + 7], Int32)
            spheres = _array(descriptors[row + 10], Float32)
            first, second = first_ids[pair], second_ids[pair]
            center1, r1 = _load4(spheres, first)
            center2, r2 = _load4(spheres, second)
            gap = _sub(center1, center2)
            reach = r1 + r2 + radius
            if _dot(gap, gap) <= reach * reach:
                edges = _array(descriptors[row + 3], Int32)
                a_id, b_id = edges[2 * first], edges[2 * first + 1]
                c_id, d_id = edges[2 * second], edges[2 * second + 1]
                a, b, c, d = _load3(x, a_id), _load3(x, b_id), _load3(x, c_id), _load3(x, d_id)
                u, v = _segment_parameters(a, b, c, d, settings[props + 4])
                separation = _sub(_add(a, _mul(_sub(b, a), u)), _add(c, _mul(_sub(d, c), v)))
                _contact(separation, (a_id, b_id, c_id, d_id), (1 - u, u, v - 1, -v),
                         x, current, radius, stiffness, friction, epsilon, gradient, descriptors[row + 15])


@cute.jit
def _launch(descriptors: cute.Tensor, settings: cute.Tensor, groups: Int32,
            sphere_blocks: Int32, pair_blocks: Int32, stream: driver.CUstream,
            threads: cutlass.Constexpr):
    _spheres(descriptors, threads).launch(
        grid=[sphere_blocks, groups, 2], block=[threads, 1, 1], stream=stream)
    _pairs(descriptors, settings, threads).launch(
        grid=[pair_blocks, groups, 2], block=[threads, 1, 1], stream=stream)


@lru_cache(maxsize=None)
def _compiled(device, threads):
    pointers = cute.runtime.make_fake_compact_tensor(cutlass.Int64, (cute.sym_int(),))
    settings = cute.runtime.make_fake_compact_tensor(Float32, (cute.sym_int(),))
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    with torch.cuda.device(device):
        return cute.compile(_launch, pointers, settings, Int32(1), Int32(1), Int32(1),
                            stream, threads, options="--enable-tvm-ffi")


@torch.no_grad()
def contact_gradients(instances, candidates, gradients, *, threads=128, energies=None, contact_scale=1.):
    descriptors, settings = [], []
    for index, (instance, x, gradient) in enumerate(zip(instances, candidates, gradients)):
        state, solver = instance.state, instance.solver
        model, energy = solver.model, solver.energy
        pairs = state.collision_snapshot.contacts
        config, material = model.config, model.material
        nvt, nee = len(pairs.vertex_ids), len(pairs.edge_a)
        if not config.cloth_contact_stiffness or not (nvt or nee):
            continue
        faces, edges = energy._static_tensors[1], energy._static_tensors[6]
        tensors = (x, state.positions, faces, edges, pairs.vertex_ids, pairs.face_ids, pairs.edge_a,
                   pairs.edge_b, gradient, energy._face_spheres, energy._edge_spheres)
        descriptors.append([tensor.data_ptr() for tensor in tensors]
                           + [len(faces) if nvt else 0, len(edges) if nee else 0, nvt, nee,
                              energies[index].data_ptr() if energies is not None else 0])
        friction = material.friction if material.cloth_friction is None else material.cloth_friction
        settings.append((config.cloth_contact_radius, config.cloth_contact_stiffness * contact_scale, friction,
                         config.friction_eps * config.dt, solver.config.edge_eps))
    if descriptors:
        device = candidates[0].device
        ptrs = torch.tensor(descriptors, dtype=torch.int64, pin_memory=True).view(-1).to(device, non_blocking=True)
        props = torch.tensor(settings, dtype=torch.float32, pin_memory=True).view(-1).to(device, non_blocking=True)
        spheres = max(max(row[11:13]) for row in descriptors)
        pairs = max(max(row[13:15]) for row in descriptors)
        _compiled(device, threads)(ptrs, props, len(descriptors),
                                   (spheres + threads - 1) // threads, (pairs + threads - 1) // threads)
