"""Combine enjade shell forces and trial inertia. Contact is added in soc.py."""

import torch
import triton
import triton.language as tl
from enjade.common.fields import Field


@triton.jit
def _vertices(
    X,
    TARGET,
    MASS,
    DT,
    OFFSETS,
    INCIDENCE,
    FORCES,
    GRAD,
    N,
    FORCE_STRIDE,
    B: tl.constexpr,
):
    row = tl.program_id(0) * B + tl.arange(0, B)
    i = tl.minimum(row, N - 1)
    lo = tl.load(OFFSETS + i)
    hi = tl.load(OFFSETS + i + 1)
    m = tl.load(MASS + i) / (tl.load(DT) * tl.load(DT))
    for axis in tl.static_range(3):
        dx = tl.load(X + 3 * i + axis) - tl.load(TARGET + 3 * i + axis)
        grad = m * dx
        for j in range(tl.max(hi - lo, 0)):
            code = tl.load(INCIDENCE + lo + j, lo + j < hi, 0)
            grad -= tl.load(
                FORCES + (3 * (code % 4) + axis) * FORCE_STRIDE + code // 4,
                lo + j < hi,
                0.0,
            )
        tl.store(GRAD + 3 * i + axis, grad, row < N)


class ClothForces:
    def __init__(self, owner, x):
        w, assembly = owner.integration, owner.assembly
        view = torch.from_dlpack
        self.forces = view(assembly.data.forces)
        self.offsets = view(assembly.material.offsets)
        self.incidence = view(assembly.material.incidence)
        scalars = view(w.scalars)[0]
        indices = view(w.integers)[0]
        self.dt = scalars[int(indices[Field.dt])].reshape(1)
        mass = int(indices[Field.particle_mass])
        target = int(indices[Field.inertia])
        self.mass = scalars[mass : mass + len(x), None]
        self.target = scalars[target : target + 3 * len(x)].view_as(x)
        self.x = x
        self.r = torch.empty_like(x)
        assert self.forces.stride(1) == 1
        assert all(t.is_contiguous() for t in (x, self.offsets, self.incidence))

    def force_only(self):
        _vertices[(triton.cdiv(len(self.x), 128),)](
            self.x,
            self.target,
            self.mass,
            self.dt,
            self.offsets,
            self.incidence,
            self.forces,
            self.r,
            len(self.x),
            self.forces.stride(0),
            128,
        )
