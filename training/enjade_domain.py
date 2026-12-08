"""Per-timestep material and contact randomization for independent enjade worlds."""

import torch

from enjade.aot.dispatch import programs
from enjade.common import runtime as gpu
from enjade.common.fields import Field


RANGES = {
    "membrane_scale": (0.5, 2.0),
    "bending_scale": (0.25, 4.0),
    "density_scale": (0.5, 2.0),
    "friction": (0.1, 1.25),
    "margin_scale": (0.5, 2.0),
    "fb_stiffness_scale": (0.5, 2.0),
}


class PhysicsSampler:
    def __init__(self, owners, margin):
        self.margin = margin
        self.worlds = []
        native = programs().assembly.bsr.runtime
        for owner in owners:
            assembly = owner.assembly
            world = owner.integration
            if assembly.tetrahedral or world.positions.shape[0] != 1:
                raise ValueError("Physics randomization requires independent shell worlds")
            # Compiled compact plans may be shared across otherwise independent worlds.
            # Give each force evaluation an owned coefficient buffer.
            plan = assembly.local.plan
            elements = plan.elements.clone()
            assembly.call_factors = gpu.BoundLaunch(
                native.factors, assembly.data.factors.as_cute(1), assembly.data.forces.as_cute(1),
                elements.as_cute(1), world.aligned.as_cute(2), assembly.local.prior0.as_cute(2),
                assembly.local.prior1.as_cute(2), world.integers.as_cute(1), world.scalars.as_cute(1),
                plan.tri_count, False,
            )
            coeff = torch.from_dlpack(elements.view(gpu.float32))
            membrane = coeff[:plan.tri_count, 11:15]
            bending = coeff[plan.tri_count:, 11:13]
            mass_start = int(world.integers[0, Field.particle_mass].item())
            mass = torch.from_dlpack(world.scalars)[0, mass_start:mass_start + world.positions.shape[1]]
            settings = torch.from_dlpack(world.settings)[0]
            self.worlds.append((membrane, membrane.clone(), bending, bending.clone(),
                                mass, mass.clone(), settings, settings.clone(), elements))
        self.device = self.worlds[0][0].device

    @torch.no_grad()
    def sample(self, rng):
        uniform = torch.rand((len(self.worlds), len(RANGES)), device=self.device, generator=rng)
        low = uniform.new_tensor([bounds[0] for bounds in RANGES.values()])
        high = uniform.new_tensor([bounds[1] for bounds in RANGES.values()])
        values = (low.log() + uniform * (high.log() - low.log())).exp()
        values[:, 3] = low[3] + uniform[:, 3] * (high[3] - low[3])
        for buffers, parameters in zip(self.worlds, values.unbind(), strict=True):
            membrane, rest_membrane, bending, rest_bending, mass, rest_mass, settings, base, _ = buffers
            torch.mul(rest_membrane, parameters[0], out=membrane)
            torch.mul(rest_bending, parameters[1], out=bending)
            torch.mul(rest_mass, parameters[2], out=mass)
            margin = self.margin * parameters[4]
            padding = base[1] - self.margin
            settings[1].copy_(margin + padding)
            settings[2].copy_(parameters[3])
            settings[7].copy_(base[7] * parameters[5])
            settings[10].copy_(torch.maximum(base[9], margin) + padding)
            settings[11].copy_(parameters[3])
        return values
