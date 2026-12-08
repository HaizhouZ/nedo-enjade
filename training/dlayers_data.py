"""D-LAYERS recorded multilayer states and native FB/DAT audit."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from enjade import ClothCfg, SceneCfg, ShellMaterial, TriangleMeshCfg
from training.data import read_pickle
from training.enjade_garment_data import enjade_topology
from training.enjade_legacy_data import _vto_body
from training.scan_clothtransformer_collision import Probe


class DLayersClip:
    def __init__(self, path, smpl):
        self.path = Path(path)
        meta = json.loads((self.path / "meta.json").read_text())
        human = meta["human"]
        motion = read_pickle(self.path.parent.parent / human["motion_path"])
        start, end = human["seq_start"], human["seq_end"]
        self.source_dt = 1 / human["fps"]
        self.rotations = torch.as_tensor(Rotation.from_rotvec(
            np.stack([motion["poses"][frame] for frame in range(start, end)]).reshape(-1, 3)
        ).as_matrix().reshape(-1, 24, 3, 3), dtype=torch.float32)
        self.translations = torch.as_tensor(
            np.stack([motion["trans"][frame] for frame in range(start, end)]), dtype=torch.float32)
        self.betas = torch.as_tensor(human["betas"], dtype=torch.float32)
        self.body, _ = _vto_body(Path(smpl) / f"{human['gender']}.npz")
        # The shared SMPL template is stored in enjade's z-up frame by the VTO adapter.
        # Here the D-LAYERS world is already z-up, so reconstruct its matching template.
        self.collider = enjade_topology(self.body.skin.vertices.numpy(), self.body.faces.numpy())
        self.joints = self.body.regressor @ self.body.skin.shaped_vertices(self.betas)
        self.layers, frames = [], []
        for garment in meta["garment"]:
            raw = read_pickle(self.path / f"{garment['name']}.pkl")
            scale = human["scale"]
            topology = enjade_topology(np.asarray(raw["tpose"] / scale, dtype=np.float32), raw["faces"])
            self.layers.append(topology)
            frames.append(np.asarray(raw["vertices"][:, topology.source_vertices] / scale, dtype=np.float32))
        self.positions = np.concatenate(frames, axis=1)
        if len(self.positions) != len(self.rotations) or len(self.layers) < 2:
            raise ValueError("D-LAYERS clip must have aligned body and multilayer cloth frames")
        self.labels = np.concatenate([np.full(len(layer.vertices), 1 + i, dtype=np.int32)
                                      for i, layer in enumerate(self.layers)] +
                                     [np.zeros(len(self.collider.vertices), dtype=np.int32)])

    def scene(self, *, material, contact):
        cloth = {
            f"layer_{i}": ClothCfg(
                geometry=TriangleMeshCfg(vertices=layer.vertices, faces=layer.faces),
                material=material, omit_nonmanifold_hinges=True)
            for i, layer in enumerate(self.layers)
        }
        cloth["body"] = ClothCfg(
            geometry=TriangleMeshCfg(vertices=self.collider.vertices, faces=self.collider.faces),
            material=ShellMaterial(thickness=1e-5), omit_nonmanifold_hinges=True,
            pin_where=lambda x, y, z: np.ones(len(x), dtype=bool), prescribed_collider=True)
        return SceneCfg(cloth=cloth, contact=contact)

    def body_at(self, frames):
        frames = np.asarray(frames)
        left = frames.astype(np.int64)
        right = np.minimum(left + 1, len(self.rotations) - 1)
        ids = np.concatenate((left, right))
        feature, transforms = self.body.pose_transforms(self.rotations[ids], self.joints)
        vertices = self.body.skin.deform(self.betas, feature, transforms) + self.translations[ids, None]
        before, after = np.split(vertices.numpy()[:, self.collider.source_vertices], 2)
        w = (frames - left).astype(np.float32)[:, None, None]
        return before + w * (after - before)

    def timestep(self, frame, dt):
        end = frame + dt / self.source_dt
        if frame < 1 or not 0 < dt or end > len(self.positions) - 1:
            raise ValueError("Timestep falls outside D-LAYERS recording")
        left = int(end)
        right = min(left + 1, len(self.positions) - 1)
        frames = [frame, left, right]
        feature, transforms = self.body.pose_transforms(self.rotations[frames], self.joints)
        vertices = self.body.skin.deform(self.betas, feature, transforms) + self.translations[frames, None]
        body, before, after = vertices.numpy()[:, self.collider.source_vertices]
        target = before + (end - left) * (after - before)
        q = self.positions[frame]
        velocity = (q - self.positions[frame - 1]) / self.source_dt
        return (np.concatenate((q, body)), np.concatenate((velocity, (target - body) / dt)),
                np.concatenate((q, target)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", type=Path)
    parser.add_argument("--smpl", type=Path, default=Path(".cache/data/smpl"))
    parser.add_argument("--stride", type=int, default=10)
    args = parser.parse_args()
    clip = DLayersClip(args.clip, args.smpl)
    for hz in (480, 120, 30):
        probe = Probe(clip, hz, 0.0005, check_assembly=False)
        for frame in range(1, len(clip.positions) - 2, args.stride):
            check = probe(frame)
            print(json.dumps({"clip": args.clip.name, **check}), flush=True)


if __name__ == "__main__":
    main()
