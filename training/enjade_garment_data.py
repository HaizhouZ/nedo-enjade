"""Prepare real garment topology and SMPL motion pairs for enjade timesteps."""

from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import torch

from enjade import ClothCfg, ContactSettings, SceneCfg, ShellMaterial, TriangleMeshCfg
from training.data import Body, apply_motion_windows, load_garments, load_motions


@dataclass(frozen=True)
class GarmentTopology:
    vertices: np.ndarray
    faces: np.ndarray
    source_vertices: np.ndarray
    duplicate_faces: int
    flipped_faces: int
    omitted_hinges: int


def enjade_topology(vertices, faces):
    vertices = np.asarray(vertices)
    faces = np.asarray(faces, dtype=np.int32)
    _, keep = np.unique(np.sort(faces, axis=1), axis=0, return_index=True)
    triangles = faces[np.sort(keep)].copy()
    incidence = defaultdict(list)
    for face, (a, b, c) in enumerate(triangles):
        for u, v in ((a, b), (b, c), (c, a)):
            incidence[min(u, v), max(u, v)].append((face, u < v))
    neighbors = [[] for _ in triangles]
    for members in incidence.values():
        if len(members) == 2:
            (a, winding_a), (b, winding_b) = members
            flip = int(winding_a == winding_b)
            neighbors[a].append((b, flip))
            neighbors[b].append((a, flip))
    flips = np.full(len(triangles), -1, dtype=np.int8)
    for seed in range(len(triangles)):
        if flips[seed] >= 0:
            continue
        flips[seed] = 0
        stack = [seed]
        while stack:
            current = stack.pop()
            for other, parity in neighbors[current]:
                required = flips[current] ^ parity
                if flips[other] < 0:
                    flips[other] = required
                    stack.append(other)
                elif flips[other] != required:
                    raise ValueError("Garment has an inconsistent winding cycle")
    flipped = flips.astype(bool)
    triangles[flipped] = triangles[flipped][:, [0, 2, 1]]
    source, inverse = np.unique(triangles, return_inverse=True)
    return GarmentTopology(vertices[source], inverse.reshape(triangles.shape).astype(np.int32),
                           source, len(faces) - len(triangles), int(flipped.sum()),
                           sum(len(members) > 2 for members in incidence.values()))


def z_up(positions):
    """Convert the NeDO assets' y-up frame to enjade's right-handed z-up frame."""
    return positions[..., [0, 2, 1]] * positions.new_tensor([1, -1, 1])


class EnjadeGarmentCorpus:
    def __init__(self, root, amass, windows, manifest, *, device="cuda"):
        self.root = Path(root)
        names = Path(manifest).read_text().splitlines()
        self.garments = {g.name: g for g in load_garments(
            self.root, [name.strip() for name in names if name.strip() and not name.startswith("#")], device)}
        self.motions = {m.name: m for m in apply_motion_windows(
            load_motions(self.root, Path(amass) if amass else None), json.loads(Path(windows).read_text()))}
        self.bodies = {gender: Body(self.root / "smpl" / f"{gender}.npz", device)
                       for gender in {g.gender for g in self.garments.values()}}
        self.topologies = {}
        self.rejected = {}
        for name, garment in self.garments.items():
            try:
                self.topologies[name] = enjade_topology(z_up(garment.rest).cpu().numpy(),
                                                        garment.faces.cpu().numpy())
            except ValueError as error:
                self.rejected[name] = str(error)

    def scene(self, name, *, material=None, contact=None, with_body=True):
        topology = self.topologies[name]
        cloth = {"garment": ClothCfg(
            geometry=TriangleMeshCfg(vertices=topology.vertices, faces=topology.faces),
            material=material or ShellMaterial(), omit_nonmanifold_hinges=True)}
        if with_body:
            body = self.bodies[self.garments[name].gender]
            cloth["body"] = ClothCfg(
                geometry=TriangleMeshCfg(vertices=z_up(body.skin.vertices).cpu().numpy(),
                                         faces=body.faces.cpu().numpy()),
                material=ShellMaterial(thickness=1e-5),
                pin_where=lambda x, y, z: np.ones(len(x), dtype=bool),
                prescribed_collider=True)
        if contact is None:
            contact = ContactSettings(normal_form="fb", self_contact=True, capacity=65536 if with_body else 0)
        return SceneCfg(cloth=cloth, contact=contact)

    def timestep(self, name, motion_id, dt, rng):
        """Return skinned garment/body start positions and the next prescribed body pose."""
        garment = self.garments[name]
        motion = self.motions[motion_id]
        body = self.bodies[garment.gender]
        last = len(motion.rotations) - 1 - dt * motion.fps
        if last < 0:
            raise ValueError(f"{motion_id} is too short for dt={dt}")
        garment_q, body_q = body.clip(garment, motion, rng.uniform(0, last), 1, dt, rng)
        garment_q = z_up(garment_q)[self.topologies[name].source_vertices]
        body_q = z_up(body_q)
        positions = torch.cat((garment_q, body_q[0]))
        targets = torch.cat((garment_q, body_q[1]))
        velocities = torch.cat((torch.zeros_like(garment_q), (body_q[1] - body_q[0]) / dt))
        return positions, velocities, targets
