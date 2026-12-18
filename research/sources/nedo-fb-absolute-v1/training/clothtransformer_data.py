"""Load ClothTransformer trajectories as enjade dual-state initial conditions."""

from pathlib import Path

import numpy as np

from enjade import ClothCfg, ContactSettings, SceneCfg, ShellMaterial, TriangleMeshCfg
from training.enjade_garment_data import enjade_topology

SUBSETS = ("sims_garment_anim_all", "sims_collision_all_static_1k")
SOURCE_DT = 1 / 60


def z_up(array):
    return (array[..., [0, 2, 1]] * np.array([1, -1, 1], dtype=np.float32)).astype(np.float32)


class ClothTransformerClip:
    source_dt = SOURCE_DT

    def __init__(self, path):
        path = Path(path)
        if path.parent.name not in SUBSETS:
            raise ValueError(f"Unsupported ClothTransformer subset: {path.parent.name}")
        with np.load(path, allow_pickle=False) as source:
            self.cloth = enjade_topology(z_up(source["initial"][:, :3]), source["triangles"])
            self.collider = enjade_topology(z_up(source["collision_vertices"][0]),
                                           source["collision_triangles"])
            self.positions = z_up(source["traj"][:, self.cloth.source_vertices])
            self.velocity = z_up(source["traj_vel"][:, self.cloth.source_vertices]) / SOURCE_DT
            self.targets = z_up(source["collision_vertices"][:, self.collider.source_vertices])

    def scene(self, *, material=None, contact=None):
        return SceneCfg(
            cloth={
                "cloth": ClothCfg(
                    geometry=TriangleMeshCfg(vertices=self.cloth.vertices, faces=self.cloth.faces),
                    material=material or ShellMaterial(), omit_nonmanifold_hinges=True),
                "collider": ClothCfg(
                    geometry=TriangleMeshCfg(vertices=self.collider.vertices, faces=self.collider.faces),
                    material=ShellMaterial(thickness=1e-5), omit_nonmanifold_hinges=True,
                    pin_where=lambda x, y, z: np.ones(len(x), dtype=bool),
                    prescribed_collider=True),
            },
            contact=contact or ContactSettings(normal_form="fb", self_contact=True, capacity=65536),
        )

    def timestep(self, frame, dt):
        """Use native cloth positions and interpolate the prescribed collider target."""
        end = frame + dt / self.source_dt
        if frame < 1 or dt <= 0 or end > len(self.targets) - 1:
            raise ValueError("Timestep falls outside the recorded motion")
        left = int(end)
        fraction = end - left
        start = self.targets[frame]
        target = self.targets[left]
        if fraction:
            target = target * (1 - fraction) + self.targets[left + 1] * fraction
        cloth = self.positions[frame]
        return (np.concatenate((cloth, start)),
                np.concatenate((self.velocity[frame], (target - start) / dt)),
                np.concatenate((cloth, target)))
