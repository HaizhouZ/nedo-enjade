"""Post-trial incremental potential using the upstream NeDO shell functions."""
import torch
import warp as wp
from enjade.common.fields import Field
from nedo.energy.kernels import stretching, bending
from nedo.warp_utils import from_torch, warp_stream


@wp.kernel
def shell_terms(x: wp.array[wp.vec3], indices: wp.array2d[wp.int32],
                data: wp.array2d[float], triangles: int, energy: wp.array[float],
                gradient: wp.array[wp.vec3]):
    e = wp.tid()
    energy[e] = 0.0
    if (indices[e, 6] & 1) and indices[e, 0] >= 0 and indices[e, 1] >= 0:
        i = indices[e, 0]
        j = indices[e, 1]
        k = indices[e, 2]
        if e < triangles:
            mu = data[e, 11]
            bulk = data[e, 14]
            slope = (bulk * (1.e-10 - 1.0) - mu) / 2.e-10
            value, gj, gk = stretching(x[j]-x[i], x[k]-x[i],
                data[e,7], data[e,9], data[e,8], data[e,10],
                data[e,16], mu, bulk, slope, True, True)
            energy[e] = value
            wp.atomic_add(gradient, i, -gj-gk)
            wp.atomic_add(gradient, j, gj)
            wp.atomic_add(gradient, k, gk)
        else:
            l = indices[e, 3]
            value, gi, gj, gk, gl = bending(x[i], x[j], x[k], x[l],
                data[e,7]*data[e,11], True, True)
            energy[e] = value
            wp.atomic_add(gradient, i, gi)
            wp.atomic_add(gradient, j, gj)
            wp.atomic_add(gradient, k, gk)
            wp.atomic_add(gradient, l, gl)


class ClothBulkEnergy:
    def __init__(self, owner, x, n):
        wp.init()
        w = owner.integration
        plan = owner.assembly.local.plan
        table = torch.from_dlpack(plan.elements).view(torch.int32)
        ints = torch.from_dlpack(w.integers)[0]
        scalars = torch.from_dlpack(w.scalars)[0]
        self.dt = scalars[int(ints[Field.dt])].reshape(1)
        start = int(ints[Field.particle_mass])
        self.mass = scalars[start:start+n, None]
        start = int(ints[Field.inertia])
        self.target = scalars[start:start+3*n].view(n,3)
        self.x = x
        self.n = n
        self.r = torch.empty_like(x)
        self.terms = x.new_empty(len(table))
        self.value = x.new_zeros(())
        self.args = [from_torch(x, dtype=wp.vec3), from_torch(table),
                     from_torch(table.view(torch.float32)), plan.tri_count,
                     from_torch(self.terms), from_torch(self.r, dtype=wp.vec3)]

    def __call__(self):
        # enjade already includes gravity in its inertial target. Completing
        # the square changes only a frame-dependent constant in the energy.
        displacement = self.x[:self.n] - self.target
        inertia = self.mass * displacement / self.dt.square()
        self.r[:self.n].copy_(inertia)
        self.r[self.n:].zero_()
        wp.launch(shell_terms, len(self.terms), inputs=self.args,
                  device=str(self.x.device), stream=warp_stream(self.x.device))
        self.value.copy_(0.5 * (inertia * displacement).sum() + self.terms.sum())
