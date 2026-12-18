"""Batched cloth inertial, gravity, body-plane and elastic forces."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from nedo.energy.physical import _stretching_coefficients


class TensorPhysics:
    """Torch storage for the training-only Triton and CuTe force kernels."""

    def __init__(self, model):
        self._static_tensors = (
            model.vertex_mass, model.faces.int().contiguous(), model.dm_inverse,
            model.face_area, model.bending_indices.int().contiguous(), model.bending_weight,
            model.edges.int().contiguous(),
        )
        self._face_spheres = model.rest.new_empty((len(model.faces), 4))
        self._edge_spheres = model.rest.new_empty((len(model.edges), 4))


@triton.jit
def _pointer(row, index: tl.constexpr, dtype: tl.constexpr):
    return tl.cast(tl.load(row + index), tl.pointer_type(dtype))


@triton.jit
def _load3(pointer, index, valid):
    return (tl.load(pointer + 3 * index, valid, other=0),
            tl.load(pointer + 3 * index + 1, valid, other=0),
            tl.load(pointer + 3 * index + 2, valid, other=0))


@triton.jit
def _sub(a, b):
    return a[0] - b[0], a[1] - b[1], a[2] - b[2]


@triton.jit
def _add(a, b):
    return a[0] + b[0], a[1] + b[1], a[2] + b[2]


@triton.jit
def _mul(a, scalar):
    return a[0] * scalar, a[1] * scalar, a[2] * scalar


@triton.jit
def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@triton.jit
def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


@triton.jit
def _scatter(pointer, index, value, valid):
    tl.atomic_add(pointer + 3 * index, value[0], mask=valid, sem="relaxed")
    tl.atomic_add(pointer + 3 * index + 1, value[1], mask=valid, sem="relaxed")
    tl.atomic_add(pointer + 3 * index + 2, value[2], mask=valid, sem="relaxed")


@triton.jit
def _vertex_forces(pointers, sizes, arguments, values, block: tl.constexpr, measure: tl.constexpr):
    mesh = tl.program_id(1)
    row = pointers + mesh * 14
    count = sizes + mesh * 6
    p = arguments + mesh * 9
    i = tl.program_id(0) * block + tl.arange(0, block)
    valid = i < tl.load(count)
    x = _load3(_pointer(row, 0, tl.float32), i, valid)
    inertial = _load3(_pointer(row, 1, tl.float32), i, valid)
    mass = tl.load(_pointer(row, 4, tl.float32) + i, valid, other=0)
    dt = tl.load(p)
    difference = _sub(x, inertial)
    gx, gy, gz = _mul(difference, mass / (dt * dt))
    normal_energy = tl.full((block,), 0, tl.float32)
    friction_energy = tl.full((block,), 0, tl.float32)
    gy += mass * tl.load(p + 1)
    planes = tl.load(count + 3)
    if planes > 0:
        current = _load3(_pointer(row, 2, tl.float32), i, valid)
        radius, stiffness = tl.load(p + 2), tl.load(p + 3)
        friction, epsilon = tl.load(p + 4), tl.load(p + 5)
        for j in range(planes):
            index = i * planes + j
            normal = _load3(_pointer(row, 11, tl.float32), index, valid)
            point = _load3(_pointer(row, 12, tl.float32), index, valid)
            motion = _load3(_pointer(row, 13, tl.float32), index, valid)
            distance = _dot(_sub(x, point), normal)
            penetration = tl.maximum(radius - distance, 0.0)
            load = stiffness * (penetration / radius) * penetration
            delta = _sub(_sub(x, current), motion)
            tangent = _sub(delta, _mul(normal, _dot(delta, normal)))
            length = tl.sqrt(_dot(tangent, tangent))
            ratio = tl.minimum(length / epsilon, 1.0)
            slip = _mul(tangent, tl.where(length > 0.0, friction * load * ratio * (2.0 - ratio)
                                                  / tl.where(length > 0.0, length, 1.0), 0.0))
            cx, cy, cz = _sub(_sub(slip, _mul(normal, _dot(slip, normal))), _mul(normal, load))
            if measure:
                normal_energy += load * penetration / 3.0
                friction_energy += friction * load * tl.where(
                    length < epsilon, length * ratio * (1.0 - ratio / 3.0), length - epsilon / 3.0)
            gx += cx
            gy += cy
            gz += cz
    out = _pointer(row, 3, tl.float32) + 3 * i
    tl.store(out, gx, valid)
    tl.store(out + 1, gy, valid)
    tl.store(out + 2, gz, valid)
    if measure:
        value = values + mesh * 8
        tl.atomic_add(value, tl.sum(mass * _dot(difference, difference) / (2.0 * dt * dt), axis=0),
                      sem="relaxed")
        tl.atomic_add(value + 3, tl.sum(mass * tl.load(p + 1) * x[1], axis=0), sem="relaxed")
        tl.atomic_add(value + 4, tl.sum(tl.where(valid, normal_energy, 0), axis=0), sem="relaxed")
        tl.atomic_add(value + 5, tl.sum(tl.where(valid, friction_energy, 0), axis=0), sem="relaxed")


@triton.jit
def _normal_derivative(normal, length, gradient):
    return _mul(_sub(gradient, _mul(normal, _dot(normal, gradient))), 1.0 / length)


@triton.jit
def _elastic_forces(pointers, sizes, arguments, values, block: tl.constexpr,
                    hinges: tl.constexpr, measure: tl.constexpr):
    mesh = tl.program_id(1)
    row = pointers + mesh * 14
    count = sizes + mesh * 6
    p = arguments + mesh * 9
    i = tl.program_id(0) * block + tl.arange(0, block)
    x, out = _pointer(row, 0, tl.float32), _pointer(row, 3, tl.float32)
    if not hinges:
        valid = i < tl.load(count + 1)
        face = _pointer(row, 5, tl.int32) + 3 * i
        a = tl.load(face, valid, 0)
        b = tl.load(face + 1, valid, 0)
        c = tl.load(face + 2, valid, 0)
        xa = _load3(x, a, valid)
        e0 = _sub(_load3(x, b, valid), xa)
        e1 = _sub(_load3(x, c, valid), xa)
        dm = _pointer(row, 6, tl.float32) + 4 * i
        m00, m01 = tl.load(dm, valid, 0), tl.load(dm + tl.load(count + 5), valid, 0)
        m10, m11 = tl.load(dm + tl.load(count + 4), valid, 0), tl.load(dm + 3, valid, 0)
        f0 = _add(_mul(e0, m00), _mul(e1, m10))
        f1 = _add(_mul(e0, m01), _mul(e1, m11))
        normal = _cross(f0, f1)
        determinant = _dot(normal, normal)
        ratio = tl.sqrt(tl.maximum(determinant, 1e-20))
        mu, bulk, slope = tl.load(p + 6), tl.load(p + 7), tl.load(p + 8)
        derivative = tl.where(determinant < 1e-20, slope, (bulk * (ratio - 1.0) - mu) / (2.0 * ratio))
        area = tl.load(_pointer(row, 7, tl.float32) + i, valid, 0)
        s0 = _mul(_add(_mul(f0, mu), _mul(_cross(f1, normal), 2.0 * derivative)), area)
        s1 = _mul(_add(_mul(f1, mu), _mul(_cross(normal, f0), 2.0 * derivative)), area)
        g1 = _add(_mul(s0, m00), _mul(s1, m01))
        g2 = _add(_mul(s0, m10), _mul(s1, m11))
        _scatter(out, a, _mul(_add(g1, g2), -1.0), valid)
        _scatter(out, b, g1, valid)
        _scatter(out, c, g2, valid)
        if measure:
            volume = ratio - 1.0
            density = 0.5 * mu * (_dot(f0, f0) + _dot(f1, f1) - 2.0 * ratio) + 0.5 * bulk * volume * volume
            density += tl.where(determinant < 1e-20, slope * (determinant - 1e-20), 0)
            tl.atomic_add(values + mesh * 8 + 1, tl.sum(tl.where(valid, area * density, 0), axis=0),
                          sem="relaxed")
    else:
        valid = i < tl.load(count + 2)
        edge = _pointer(row, 8, tl.int32) + 4 * i
        h0, h1 = tl.load(edge, valid, 0), tl.load(edge + 1, valid, 0)
        h2, h3 = tl.load(edge + 2, valid, 0), tl.load(edge + 3, valid, 0)
        x0, x1 = _load3(x, h0, valid), _load3(x, h1, valid)
        x2, x3 = _load3(x, h2, valid), _load3(x, h3, valid)
        a, b = _sub(x2, x0), _sub(x3, x0)
        c, d = _sub(x3, x1), _sub(x2, x1)
        first, second, e = _cross(a, b), _cross(c, d), _sub(x3, x2)
        al, bl, el = tl.sqrt(_dot(first, first)), tl.sqrt(_dot(second, second)), tl.sqrt(_dot(e, e))
        valid = valid & (al >= 1e-6) & (bl >= 1e-6) & (el >= 1e-6)
        al, bl, el = tl.where(valid, al, 1.0), tl.where(valid, bl, 1.0), tl.where(valid, el, 1.0)
        n1, n2, tangent = _mul(first, 1.0 / al), _mul(second, 1.0 / bl), _mul(e, 1.0 / el)
        cross = _cross(n1, n2)
        cosine, sine = _dot(n1, n2), _dot(tangent, cross)
        weight = tl.load(_pointer(row, 9, tl.float32) + i, valid, 0)
        angle = libdevice.atan2(sine, cosine)
        scale = weight * angle / tl.where(valid, cosine * cosine + sine * sine, 1.0)
        dc, ds = -sine * scale, cosine * scale
        g1 = _normal_derivative(n1, al, _add(_mul(n2, dc), _mul(_cross(n2, tangent), ds)))
        g2 = _normal_derivative(n2, bl, _add(_mul(n1, dc), _mul(_cross(tangent, n1), ds)))
        ge = _normal_derivative(tangent, el, _mul(cross, ds))
        ga, gb = _cross(b, g1), _cross(g1, a)
        gc, gd = _cross(d, g2), _cross(g2, c)
        _scatter(out, h0, _mul(_add(ga, gb), -1.0), valid)
        _scatter(out, h1, _mul(_add(gc, gd), -1.0), valid)
        _scatter(out, h2, _sub(_add(ga, gd), ge), valid)
        _scatter(out, h3, _add(_add(gb, gc), ge), valid)
        if measure:
            tl.atomic_add(values + mesh * 8 + 2, tl.sum(tl.where(valid, 0.5 * weight * angle * angle, 0), axis=0),
                          sem="relaxed")


def _transfer(value, dtype, device):
    return torch.tensor(value, dtype=dtype, pin_memory=True).to(device, non_blocking=True)


@torch.no_grad()
def batch_gradient(instances, candidates, *, cute_contact=None, energies=None, contact_scale=1.):
    gradients = [torch.empty_like(x) for x in candidates]
    pointers, sizes, params = [], [], []
    for instance, candidate, out in zip(instances, candidates, gradients):
        solver, state = instance.solver, instance.state
        model = solver.model
        mass, faces, dm, area, hinges, bending, _ = solver.energy._static_tensors
        config, material = model.config, model.material
        body = state.body_contact
        planes = 0 if body is None else body.collision_points.shape[1]
        contact = [0, 0, 0] if body is None else [
            body.collision_normals.data_ptr(), body.collision_points.data_ptr(),
            body.collision_displacement.data_ptr()]
        tensors = (candidate, state.inertial, state.positions, out, mass, faces, dm, area, hinges, bending)
        pointers.append([tensor.data_ptr() for tensor in tensors] + [0] + contact)
        sizes.append((len(candidate), len(faces), len(hinges), planes, dm.stride(1), dm.stride(2)))
        bulk, slope = _stretching_coefficients(material)
        params.append((config.dt, config.gravity, config.body_contact_radius, config.body_contact_stiffness * contact_scale,
                       material.friction, config.friction_eps * config.dt, material.tri_ke, bulk, slope))

    device = candidates[0].device
    pointer_rows = _transfer(pointers, torch.int64, device)
    size_rows = _transfer(sizes, torch.int32, device)
    arguments = _transfer(params, torch.float32, device)
    group = len(candidates)
    block = 128
    _vertex_forces[(triton.cdiv(max(s[0] for s in sizes), block), group)](
        pointer_rows, size_rows, arguments, energies, block, energies is not None, enable_fp_fusion=False)
    for hinges in (False, True):
        count = max(s[2 if hinges else 1] for s in sizes)
        if count:
            _elastic_forces[(triton.cdiv(count, block), group)](
                pointer_rows, size_rows, arguments, energies, block, hinges, energies is not None, enable_fp_fusion=False)
    if cute_contact is not None:
        cute_contact(instances, candidates, gradients, energies=energies, contact_scale=contact_scale)
    else:
        for instance, candidate, out in zip(instances, candidates, gradients):
            state = instance.state
            instance.solver.energy.add_self_contact(candidate, state.positions, out,
                                                    state.collision_snapshot.contacts)
    return gradients
