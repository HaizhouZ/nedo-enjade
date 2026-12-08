"""Legacy VTO rollout and ContourCraft outfit candidates."""

from functools import lru_cache
import re
from threading import Lock
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from enjade import ClothCfg, SceneCfg, TriangleMeshCfg
from training.clothtransformer_data import ClothTransformerClip, z_up
from training.data import Body, read_pickle
from training.enjade_garment_data import enjade_topology


_VTO_REFERENCE_LOCK = Lock()


@lru_cache(maxsize=2)
def _vto_shirt(root):
    garment = read_pickle(root / "hood_data/aux_data/garments_dict.pkl")["tshirt"]
    return np.asarray(garment["rest_pos"]).copy()


@lru_cache(maxsize=4)
def _vto_body(path):
    body = Body(path, "cpu")
    collider = enjade_topology(z_up(body.skin.vertices.numpy()), body.faces.numpy())
    return body, collider


class VTOClip(ClothTransformerClip):
    def __init__(self, path, root):
        raw = read_pickle(path)
        with _VTO_REFERENCE_LOCK:
            rest = _vto_shirt(root)
        self.source_dt = float(raw["conf"]["frame_time"])
        self.cloth = enjade_topology(z_up(rest), raw["faces"])
        ids = self.cloth.source_vertices
        self.positions = z_up(raw["vertices"][:, ids])
        self.velocity = np.zeros_like(self.positions)
        self.velocity[1:] = np.diff(self.positions, axis=0) / self.source_dt

        name = raw["conf"]["obstacles"][0]["SMPL_model"]["path"]
        match = re.search(r"basicModel_([fm])_", name)
        if match is None:
            raise ValueError(f"Unknown VTO body model {name}")
        gender = {"f": "female", "m": "male"}[match[1]]
        with _VTO_REFERENCE_LOCK:
            body, self.collider = _vto_body(root / "smpl" / f"{gender}.npz")
        self.rotations = torch.from_numpy(Rotation.from_rotvec(raw["pose"].reshape(-1, 3))
                                         .as_matrix().reshape(-1, 24, 3, 3)).float()
        self.translations = torch.as_tensor(raw["translation"]).float()
        shapes = torch.as_tensor(raw["shape"], dtype=torch.float32)
        if not torch.equal(shapes, shapes[:1].expand_as(shapes)):
            raise ValueError("VTO clip has changing body shape")
        self.betas = shapes[0]
        self.body = body
        self.joints = body.regressor @ body.skin.shaped_vertices(self.betas)

    def body_at(self, frames):
        frames = np.asarray(frames)
        left = frames.astype(np.int64)
        right = np.minimum(left + 1, len(self.rotations) - 1)
        indices = np.concatenate((left, right))
        feature, transforms = self.body.pose_transforms(self.rotations[indices], self.joints)
        vertices = self.body.skin.deform(self.betas, feature, transforms) + self.translations[indices, None]
        before, after = np.split(z_up(vertices.numpy()[:, self.collider.source_vertices]), 2)
        fraction = (frames - left).astype(np.float32)[:, None, None]
        return before + fraction * (after - before)

    def timestep(self, frame, dt):
        end = frame + dt / self.source_dt
        if frame < 1 or dt <= 0 or end > len(self.positions) - 1:
            raise ValueError("Timestep falls outside the recorded motion")
        left = int(end)
        right = min(left + 1, len(self.positions) - 1)
        frames = [frame, left, right]
        feature, transforms = self.body.pose_transforms(self.rotations[frames], self.joints)
        vertices = self.body.skin.deform(self.betas, feature, transforms) + self.translations[frames, None]
        start, before, after = z_up(vertices.numpy()[:, self.collider.source_vertices])
        fraction = end - left
        target = before * (1 - fraction) + after * fraction
        cloth = self.positions[frame]
        return (np.concatenate((cloth, start)),
                np.concatenate((self.velocity[frame], (target - start) / dt)),
                np.concatenate((cloth, target)))


OUTFITS = (
    ("ben_004::top_tshirt", "ben_004::top_vest"),
    ("ben_004::top_tshirt", "ben_004::top_coat"),
    ("aneko_015::top_shirt", "aneko_015::top_jacket"),
    ("beatrice_019::top_shirt", "beatrice_019::top_apron"),
)


class ContourLayers:
    """A same-outfit pair of free shells in their native reference coordinates."""

    def __init__(self, root, names):
        directory = Path(root) / "ccraft_data/aux_data/garment_dicts/smpl"
        garments = [read_pickle(directory / f"{name}.pkl") for name in names]
        self.layers = [enjade_topology(z_up(g["rest_pos"]), g["faces"]) for g in garments]
        self.cloth, self.collider = self.layers
        self.positions = self.cloth.vertices[None]
        self.targets = self.collider.vertices[None]
        self.second_layer_start = len(self.cloth.vertices)
        self.outer_offset = 0.0

    def scene(self, *, material, contact):
        return SceneCfg(cloth={
            f"layer_{index}": ClothCfg(
                geometry=TriangleMeshCfg(vertices=layer.vertices, faces=layer.faces),
                material=material, omit_nonmanifold_hinges=True)
            for index, layer in enumerate(self.layers)
        }, contact=contact)

    def timestep(self, frame, dt):
        inner, outer = (layer.vertices.copy() for layer in self.layers)
        center = (inner.max(axis=0) + inner.min(axis=0)) * 0.5
        radial = outer - center
        radial[:, 2] = 0
        length = np.linalg.norm(radial, axis=1, keepdims=True)
        outer += self.outer_offset * radial / np.maximum(length, 1e-6)
        q = np.concatenate((inner, outer))
        q[:, 2] -= q[:, 2].min() - 0.08
        return q, np.zeros_like(q), q.copy()
