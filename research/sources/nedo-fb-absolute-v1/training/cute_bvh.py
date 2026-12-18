"""CuTe DSL point queries on a refittable, Morton-ordered body BVH."""
from functools import lru_cache

import cutlass
from cutlass import Float32, Int32, cute
from cuda.bindings import driver
import numpy as np
import torch

from nedo.state import ContactPlanes
from training.cute_contact import _add, _closest, _cross, _dot, _length, _load3, _mul, _sub


@cute.jit
def _triangle_hit(point, a, b, c):
    # Deterministic parity ray using Warp's default perturbation and seed.
    direction = (Float32(1.0297010422), Float32(1.086472261), Float32(1.034694922))
    ab, ac = _sub(b, a), _sub(c, a)
    h = _cross(direction, ac)
    determinant = _dot(ab, h)
    hit = cutlass.Boolean(False)
    if cute.math.abs(determinant) > 1e-20:
        origin = _sub(point, a)
        u = _dot(origin, h) / determinant
        q = _cross(origin, ab)
        v = _dot(direction, q) / determinant
        t = _dot(ac, q) / determinant
        hit = (u >= 0.0) & (v >= 0.0) & (u + v <= 1.0) & (t >= 0.0)
    return hit


@cute.jit
def _box_distance(point, low, high):
    accum = Float32(0)
    for axis in cutlass.range_constexpr(3):
        delta = cute.arch.fmax(Float32(0), cute.arch.fmax(low[axis] - point[axis], point[axis] - high[axis]))
        accum += delta * delta
    return accum


@cute.jit
def _closest_candidate(point, node, leaf_start, width: cutlass.Constexpr,
                       triangles, current, future, best, nearest, normal, motion):
    start = (node - leaf_start) * width
    for offset in cutlass.range_constexpr(width):
        t = start + offset
        if 3 * t < triangles.shape[0]:
            a_id, b_id, c_id = triangles[3 * t], triangles[3 * t + 1], triangles[3 * t + 2]
            a, b, c = _load3(future, a_id), _load3(future, b_id), _load3(future, c_id)
            ab, ac, bc = _sub(b, a), _sub(c, a), _sub(c, b)
            face_normal = _cross(ab, ac)
            length = _length(face_normal)
            if length > 1e-6 * (_dot(ab, ab) + _dot(ac, ac) + _dot(bc, bc)):
                closest, u, v, w = _closest(point, a, b, c)
                delta = _sub(point, closest)
                dist = _dot(delta, delta)
                if dist < best:
                    best, nearest = dist, closest
                    normal = _mul(face_normal, 1.0 / length)
                    motion = _add(_add(_mul(_sub(a, _load3(current, a_id)), u),
                                       _mul(_sub(b, _load3(current, b_id)), v)),
                                  _mul(_sub(c, _load3(current, c_id)), w))
    return best, nearest, normal, motion


@cute.kernel
def _body_query(vertices: cute.Tensor, current: cute.Tensor, future: cute.Tensor,
                triangles: cute.Tensor, lower: cute.Tensor, upper: cute.Tensor,
                escape: cute.Tensor, point_out: cute.Tensor, motion_out: cute.Tensor,
                normal_out: cute.Tensor, leaf_start: Int32, width: cutlass.Constexpr, fanout: cutlass.Constexpr):
    tx, _, _ = cute.arch.thread_idx()
    block, _, _ = cute.arch.block_idx()
    i = block * 128 + tx
    if 3 * i < vertices.shape[0]:
        point = _load3(vertices, i)
        direction = (Float32(1.0297010422), Float32(1.086472261), Float32(1.034694922))
        best = Float32(1e20)
        hits = Int32(0)
        nearest = point
        motion = Float32(0), Float32(0), Float32(0)
        face_normal = Float32(0), Float32(1), Float32(0)
        # Seed a tight radius by descending the nearer child, before the threaded traversal.
        near_leaf = Int32(1)
        while near_leaf < leaf_start:
            first_child = fanout * (near_leaf - 1) + 2
            near_leaf = first_child
            nearest_box = _box_distance(point, _load3(lower, first_child), _load3(upper, first_child))
            for lane in cutlass.range_constexpr(1, fanout):
                child = first_child + lane
                distance_to_box = _box_distance(point, _load3(lower, child), _load3(upper, child))
                if distance_to_box < nearest_box:
                    near_leaf = child
                    nearest_box = distance_to_box
        best, nearest, face_normal, motion = _closest_candidate(
            point, near_leaf, leaf_start, width, triangles, current, future, best, nearest, face_normal, motion)
        node = Int32(1)
        while node > 0:
            lo, hi = _load3(lower, node), _load3(upper, node)
            ray_low, ray_high = Float32(0), Float32(1e30)
            squared = Float32(0)
            for axis in cutlass.range_constexpr(3):
                ray_low = cute.arch.fmax(ray_low, (lo[axis] - point[axis]) / direction[axis])
                ray_high = cute.arch.fmin(ray_high, (hi[axis] - point[axis]) / direction[axis])
                dx = cute.arch.fmax(Float32(0), cute.arch.fmax(lo[axis] - point[axis], point[axis] - hi[axis]))
                squared += dx * dx
            ray_candidate = ray_low <= ray_high
            distance_candidate = squared <= best
            if ray_candidate | distance_candidate:
                if node < leaf_start:
                    node = fanout * (node - 1) + 2
                else:
                    start = (node - leaf_start) * width
                    for offset in cutlass.range_constexpr(width):
                        t = start + offset
                        if 3 * t < triangles.shape[0]:
                            a_id, b_id, c_id = triangles[3 * t], triangles[3 * t + 1], triangles[3 * t + 2]
                            a, b, c = _load3(future, a_id), _load3(future, b_id), _load3(future, c_id)
                            if ray_candidate:
                                if _triangle_hit(point, a, b, c):
                                    hits += 1
                            if distance_candidate & (node != near_leaf):
                                ab, ac, bc = _sub(b, a), _sub(c, a), _sub(c, b)
                                normal = _cross(ab, ac)
                                length = _length(normal)
                                if length >= 1e-6 * (_dot(ab, ab) + _dot(ac, ac) + _dot(bc, bc)):
                                    closest, u, v, w = _closest(point, a, b, c)
                                    delta = _sub(point, closest)
                                    squared = _dot(delta, delta)
                                    if squared < best:
                                        best, nearest = squared, closest
                                        face_normal = _mul(normal, 1.0 / cute.arch.fmax(length, Float32(1e-20)))
                                        motion = _add(_add(_mul(_sub(a, _load3(current, a_id)), u),
                                                           _mul(_sub(b, _load3(current, b_id)), v)),
                                                      _mul(_sub(c, _load3(current, c_id)), w))
                    node = escape[node]
            else:
                node = escape[node]
        dist = cute.math.sqrt(best)
        normal = face_normal
        if dist > 1e-7:
            sign = Float32(1)
            if hits % 2 != 0:
                sign = Float32(-1)
            normal = _mul(_sub(point, nearest), sign / dist)
        for axis in cutlass.range_constexpr(3):
            point_out[3 * i + axis] = nearest[axis]
            motion_out[3 * i + axis] = motion[axis]
            normal_out[3 * i + axis] = normal[axis]


@cute.jit
def _launch(vertices: cute.Tensor, current: cute.Tensor, future: cute.Tensor,
            triangles: cute.Tensor, lower: cute.Tensor, upper: cute.Tensor,
            escape: cute.Tensor, point_out: cute.Tensor, motion_out: cute.Tensor,
            normal_out: cute.Tensor, leaf_start: Int32, stream: driver.CUstream,
            width: cutlass.Constexpr, fanout: cutlass.Constexpr):
    _body_query(vertices, current, future, triangles, lower, upper, escape,
                point_out, motion_out, normal_out, leaf_start, width, fanout).launch(
        grid=[(vertices.shape[0] // 3 + 127) // 128, 1, 1], block=[128, 1, 1], stream=stream)


@lru_cache(maxsize=None)
def _compiled_bvh(device, width, fanout):
    tensors = [cute.runtime.make_fake_compact_tensor(dtype, (cute.sym_int(),))
               for dtype in (Float32, Float32, Float32, Int32, Float32, Float32,
                             Int32, Float32, Float32, Float32)]
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    with torch.cuda.device(device):
        return cute.compile(_launch, *tensors, Int32(1), stream, width, fanout, options="--enable-tvm-ffi")


def _morton_order(vertices, faces):
    centers = vertices[faces].mean(axis=1)
    minimum, maximum = centers.min(axis=0), centers.max(axis=0)
    coordinates = ((centers - minimum) / np.maximum(maximum - minimum, 1e-12)
                   * 1023).astype(np.uint32)
    codes = np.zeros(len(faces), np.uint32)
    for bit in range(10):
        for axis in range(3):
            codes |= ((coordinates[:, axis] >> bit) & 1) << (3 * bit + axis)
    return np.argsort(codes, kind="stable")


class CuTeBodyQuery:
    """Single-component body collider for the SMPL training path."""
    def __init__(self, faces, width, fanout=2):
        self.faces = faces
        self.width = width
        self.fanout = fanout
        self.leaves = 1
        while self.leaves * width < len(faces):
            self.leaves *= fanout
        self.leaf_start = (self.leaves - 1) // (fanout - 1) + 1
        self.graph = None

    def _refit(self):
        primitives = self.vertices[self.indices]
        low, high = primitives.amin(dim=1), primitives.amax(dim=1)
        self.lower[self.leaf_start:].copy_(low.reshape(self.leaves, self.width, 3).amin(dim=1))
        self.upper[self.leaf_start:].copy_(high.reshape(self.leaves, self.width, 3).amax(dim=1))
        child, count = self.leaf_start, self.leaves
        while count > 1:
            parent = (child - 2) // self.fanout + 1
            self.lower[parent:child].copy_(
                self.lower[child:child + count].view(-1, self.fanout, 3).amin(dim=1))
            self.upper[parent:child].copy_(
                self.upper[child:child + count].view(-1, self.fanout, 3).amax(dim=1))
            child, count = parent, count // self.fanout

    def _initialize(self, future):
        order = _morton_order(future.cpu().numpy(), self.faces.cpu().numpy())
        perm = torch.as_tensor(order, device=future.device)
        self.triangles = self.faces[perm].to(torch.int32).contiguous()
        pad = self.leaves * self.width - len(self.triangles)
        self.indices = torch.nn.functional.pad(self.triangles.long(), (0, 0, 0, pad))
        # Padding uses a duplicate body vertex. Its bounds may add work but
        # padded faces are never visited by the narrow phase.
        nodes = self.leaf_start + self.leaves
        escapes = [0]
        for node in range(1, nodes):
            sibling = node
            while sibling > 1 and (sibling - 2) % self.fanout == self.fanout - 1:
                sibling = (sibling - 2) // self.fanout + 1
            escapes.append(sibling + 1 if sibling > 1 else 0)
        self.escape = torch.tensor(escapes, device=future.device, dtype=torch.int32)
        self.vertices = future.clone()
        self.lower, self.upper = future.new_empty((nodes, 3)), future.new_empty((nodes, 3))
        self.graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream(device=future.device)
        current = torch.cuda.current_stream(future.device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            self._refit()
        current.wait_stream(stream)
        with torch.cuda.graph(self.graph, stream=stream):
            self._refit()

    @torch.no_grad()
    def query(self, candidate, future, current):
        if self.graph is None:
            self._initialize(future)
        self.vertices.copy_(future)
        self.graph.replay()
        outputs = tuple(torch.empty_like(candidate) for _ in range(3))
        arguments = (candidate, current, future, self.triangles, self.lower, self.upper,
                     self.escape, *outputs)
        _compiled_bvh(candidate.device, self.width, self.fanout)(
            *(tensor.view(-1) for tensor in arguments), self.leaf_start)
        return ContactPlanes(*(part[:, None] for part in outputs))
