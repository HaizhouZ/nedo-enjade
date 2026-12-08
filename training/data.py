"""Build SMPL-driven training clips from public garment assets and CMU motions."""
from dataclasses import dataclass, replace
from pathlib import Path
import pickle

import numpy as np
import torch
from scipy.spatial.transform import Rotation


@dataclass
class Motion:
    name: str
    source: str
    rotations: np.ndarray
    translations: np.ndarray
    fps: float

    def sample(self, start, count, dt):
        frames = np.minimum(start + np.arange(count) * dt * self.fps, len(self.rotations) - 1)
        left = frames.astype(int)
        right = np.minimum(left + 1, len(self.rotations) - 1)
        alpha = (frames - left)[:, None, None]
        first, second = self.rotations[left], self.rotations[right]
        dot = np.sum(first * second, axis=-1, keepdims=True)
        second = np.where(dot < 0, -second, second)
        angle = np.arccos(np.abs(dot).clip(0, 1))
        denominator = np.sinc(angle / np.pi)
        weights_left = (1 - alpha) * np.sinc((1 - alpha) * angle / np.pi) / denominator
        weights_right = alpha * np.sinc(alpha * angle / np.pi) / denominator
        quat = weights_left * first + weights_right * second
        matrices = Rotation.from_quat(quat.reshape(-1, 4)).as_matrix().reshape(count, 24, 3, 3)
        translation = (1 - alpha[:, 0]) * self.translations[left] + alpha[:, 0] * self.translations[right]
        return matrices, translation - translation[0]


def read_pickle(path):
    with path.open("rb") as handle:
        return pickle.load(handle, encoding="latin1")


def load_motions(root, amass):
    motions = []
    for path in sorted(root.glob("tshirt_shape00_*.pkl")):
        name = path.stem.removeprefix("tshirt_shape00_")
        local = amass / name.split("_")[0] / f"{name}_poses.npz" if amass else None
        if local and local.is_file():
            with np.load(local) as raw:
                poses = np.zeros((len(raw["poses"]), 24, 3))
                poses[:, :22] = raw["poses"][:, :66].reshape(-1, 22, 3)
                up = Rotation.from_euler("x", -90, degrees=True)
                poses[:, 0] = (up * Rotation.from_rotvec(poses[:, 0])).as_rotvec()
                translation = up.apply(raw["trans"])
                fps = float(raw["mocap_framerate"])
            source = "AMASS/CMU"
        else:
            raw = read_pickle(path)
            poses = np.asarray(raw["pose"]).reshape(-1, 24, 3)
            translation = np.asarray(raw["translation"])
            fps = 1.0 / raw["conf"]["frame_time"]
            source = "VTO/CMU"
        rotations = Rotation.from_rotvec(poses.reshape(-1, 3)).as_quat().reshape(-1, 24, 4)
        motions.append(Motion(name, source, rotations, translation, fps))
    if not motions:
        raise ValueError(f"No VTO motion files in {root}")
    return motions


def apply_motion_windows(motions, windows):
    if {motion.name for motion in motions} != set(windows):
        raise ValueError("Motion window manifest does not match the loaded motion IDs")
    cropped = []
    for motion in motions:
        window = windows[motion.name]
        if motion.source != window["source"]:
            raise ValueError(f"{motion.name}: unexpected motion source {motion.source}")
        if motion.source == "AMASS/CMU":
            start, end = window["start_frame"], window["end_frame"]
            if not (motion.fps == window["source_fps"]
                    and len(motion.rotations) == window["source_frames"]
                    and 0 <= start < end < len(motion.rotations)):
                raise ValueError(f"{motion.name}: motion window does not match the AMASS file")
            motion = replace(motion, rotations=motion.rotations[start:end + 1].copy(),
                             translations=motion.translations[start:end + 1].copy())
        cropped.append(motion)
    return cropped


class Skin:
    def __init__(self, vertices, shape, pose, weights, device):
        def tensor(value):
            return torch.as_tensor(np.asarray(value, dtype=np.float32), device=device)

        self.vertices = tensor(vertices)
        self.shape = tensor(shape)
        self.pose = tensor(pose)
        self.weights = tensor(weights)

    def shaped_vertices(self, betas):
        return self.vertices + self.shape[..., :len(betas)] @ betas

    def deform(self, betas, feature, transforms):
        vertices = self.shaped_vertices(betas) + (feature @ self.pose).reshape(len(feature), -1, 3)
        matrices = self.weights @ transforms.flatten(2)
        matrices = matrices.reshape(-1, len(self.vertices), 3, 4)
        return (matrices[..., :3] @ vertices.unsqueeze(-1)).squeeze(-1) + matrices[..., 3]


class Body:
    def __init__(self, path, device):
        with np.load(path) as raw:
            self.skin = Skin(raw["v_template"], raw["shapedirs"],
                             raw["posedirs"].reshape(-1, 207).T, raw["weights"], device)
            self.regressor = torch.as_tensor(raw["J_regressor"], dtype=torch.float32, device=device)
            self.faces = torch.as_tensor(raw["f"], dtype=torch.long, device=device)
            self.parents = raw["kintree_table"][0, 1:].tolist()
        self.device = device

    def clip(self, garment, motion, start, steps, dt, rng, *, skinning_cache=None):
        matrices, translations = motion.sample(start, steps + 1, dt)
        rotations = torch.as_tensor(matrices, dtype=torch.float32, device=self.device)
        translation = torch.as_tensor(translations, dtype=torch.float32, device=self.device)
        betas = torch.tensor([rng.uniform(-3, 3) for _ in range(10)], dtype=torch.float32, device=self.device)
        if skinning_cache is not None:
            return skinning_cache.deform(self, garment, rotations, translation, betas)
        joints = self.regressor @ self.skin.shaped_vertices(betas)
        return self.deform_clip(garment, rotations, translation, betas, joints)

    def pose_transforms(self, rotations, joints):
        frames = rotations.shape[0]
        world_rotation = [rotations[:, 0]]
        world_joint = [joints[0].expand(frames, -1)]
        for joint, parent in enumerate(self.parents, 1):
            rotation = world_rotation[parent]
            world_joint.append(world_joint[parent] + (rotation @ (joints[joint] - joints[parent])))
            world_rotation.append(rotation @ rotations[:, joint])
        rotation = torch.stack(world_rotation, dim=1)
        shift = torch.stack(world_joint, dim=1) - (rotation @ joints[None, :, :, None]).squeeze(-1)
        transforms = torch.cat((rotation, shift[..., None]), dim=-1)
        feature = (rotations[:, 1:] - torch.eye(3, device=self.device)).flatten(1)
        return feature, transforms

    def deform_clip(self, garment, rotations, translation, betas, joints):
        feature, transforms = self.pose_transforms(rotations, joints)
        bodies = self.skin.deform(betas, feature, transforms) + translation[:, None]
        cloth = garment.skin.deform(betas, feature[:1], transforms[:1])[0]
        floor = bodies[0, :, 1].min()
        cloth[:, 1] -= floor
        bodies[..., 1] -= floor
        return cloth, bodies


@dataclass
class Garment:
    name: str
    gender: str
    skin: Skin
    rest: torch.Tensor
    faces: torch.Tensor


def load_garments(root: Path, manifest, device):
    hood = read_pickle(root / "hood_data/aux_data/garments_dict.pkl")
    contour = root / "ccraft_data/aux_data/garment_dicts/smpl"
    garments = []
    for entry in manifest:
        source, name = entry.split("/", 1)
        raw = hood[name] if source == "HOOD" else read_pickle(contour / f"{name}.pkl")
        lbs = raw["lbs"]
        skin = Skin(lbs["v"], lbs["shapedirs"], lbs["posedirs"], lbs["lbs_weights"], device)
        rest = torch.as_tensor(np.asarray(raw["rest_pos"]), dtype=torch.float32, device=device)
        faces = torch.as_tensor(np.asarray(raw["faces"]), dtype=torch.long, device=device)
        garments.append(Garment(entry, raw["gender"], skin, rest, faces))
    return garments
