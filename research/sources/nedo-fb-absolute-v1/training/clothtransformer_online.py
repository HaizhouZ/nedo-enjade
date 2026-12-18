"""Propose ClothTransformer states online and check each in native enjade."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from functools import lru_cache
import json
import math
from pathlib import Path
import random
import time

from enjade import ShellMaterial
from training.clothtransformer_data import ClothTransformerClip, SUBSETS
from training.scan_clothtransformer_collision import Probe
from training.enjade_legacy_data import ContourLayers, OUTFITS, VTOClip


@dataclass(frozen=True)
class Physics:
    hz: float
    thickness: float
    gap: float
    fb_width: float
    margin: float
    young: float
    density: float
    bending_scale: float
    friction: float
    stiffness: float

    def probe(self, clip):
        base = ShellMaterial(thickness=self.thickness, young=self.young, density=self.density)
        rigidity = self.young * self.thickness ** 3 / (12 * (1 - base.poisson ** 2))
        material = ShellMaterial(thickness=self.thickness, young=self.young, density=self.density,
                                 bending_modulus=rigidity * self.bending_scale)
        return Probe(clip, self.hz, self.margin, thickness=self.thickness, gap=self.gap,
                     fb_width=self.fb_width, material=material, friction=self.friction,
                     stiffness=self.stiffness, check_assembly=False)


def draw_physics(rng):
    def log_uniform(lo, hi):
        return math.exp(rng.uniform(math.log(lo), math.log(hi)))

    gap = log_uniform(0.00025, 0.0005)
    return Physics(
        hz=log_uniform(30, 480), thickness=log_uniform(0.0005, 0.0015),
        gap=gap, fb_width=log_uniform(0.00005, 0.0002),
        margin=log_uniform(max(gap, 0.00025), 0.001),
        young=1e5 * log_uniform(0.5, 2), density=1e3 * log_uniform(0.5, 2),
        bending_scale=log_uniform(0.25, 4), friction=rng.uniform(0.1, 1.25),
        stiffness=1e3 * log_uniform(0.5, 2),
    )


@dataclass
class AcceptedSample:
    clip: str
    physics: Physics
    check: dict
    probe: Probe

    @property
    def owner(self):
        """Native dual-state solver already initialized at the accepted frame."""
        return self.probe.owner


class SampleExhausted(RuntimeError):
    pass


class OnlineClothTransformer:
    def __init__(self, root, *, seed, hints=(), log=None, cache_size=8, legacy=None, split=None, prefetch=0, dlayers=None):
        self.root = Path(root)
        self.paths = {subset: sorted((self.root / subset).glob("sim_*.npz")) for subset in SUBSETS}
        if any(not paths for paths in self.paths.values()):
            raise ValueError("Both ClothTransformer subsets must be present")
        self.legacy = None if legacy is None else Path(legacy)
        if self.legacy is not None:
            self.paths["vto"] = sorted(self.legacy.glob("tshirt_shape00_*.pkl"))
            self.paths["contour_layers"] = list(OUTFITS)
        if dlayers is not None:
            if self.legacy is None:
                raise ValueError("D-LAYERS requires the local SMPL directory under --legacy")
            self.paths["dlayers"] = sorted({p.parent for p in Path(dlayers).rglob("meta.json")
                                             if p.parent.name.isdigit()}, key=lambda path: path.name)
            if not self.paths["dlayers"]:
                raise ValueError("No D-LAYERS clip directories found")
        if split:
            self.paths = {
                source: [p for i, p in enumerate(paths) if (i % 8 == 0) == (split == "val")]
                for source, paths in self.paths.items()
            }
        self.rng = random.Random(seed)
        self.log = log
        self.prefetch = prefetch
        self.pool = ThreadPoolExecutor(max_workers=prefetch) if prefetch else None
        self.pending = {}
        self.loader_wait_s = 0.0
        self.load = lru_cache(maxsize=cache_size)(self.load_clip)
        self.hints = {}
        self.rejected_assets = set()
        for hint in hints:
            with Path(hint).open() as rows:
                for row in map(json.loads, rows):
                    if row.get("interlayer_contacts", 0) and row.get("status") == 0:
                        self.hints.setdefault("dlayers/" + row["clip"], set()).add(row["frame"])
                    elif row.get("onset") is not None:
                        key = SUBSETS[1] + "/" + row["clip"]
                        frames = range(max(1, row["onset"] - 3), row["onset"] + 13)
                        self.hints.setdefault(key, set()).update(frames)
                    elif row.get("contacts", 0):
                        self.hints.setdefault(row["clip"], set()).add(row["frame"])

    def load_clip(self, source, key):
        if source == "dlayers":
            from training.dlayers_data import DLayersClip
            return DLayersClip(key, self.legacy / "smpl")
        if source == "vto":
            return VTOClip(key, self.legacy)
        if source == "contour_layers":
            return ContourLayers(self.legacy, key)
        return ClothTransformerClip(key)

    def physics(self):
        return draw_physics(self.rng)

    def choices(self, subset):
        return [path for path in self.paths[subset] if path not in self.rejected_assets]

    def propose_paths(self, rng, subset, count):
        choices = self.choices(subset)
        if subset == "dlayers":
            known = [path for path in choices if self.hints.get(f"dlayers/{path.name}")]
            if known:
                # Keep drawing unverified clips so a baseline audit does not define eligibility.
                return [rng.choice(known if rng.random() < 0.9 else choices)
                        for _ in range(count)]
        return rng.choices(choices, k=count)

    def submit(self, subset, paths):
        if self.pool:
            for path in paths:
                key = subset, path
                if key not in self.pending and len(self.pending) < self.prefetch:
                    self.pending[key] = self.pool.submit(self.load, *key)

    def prime(self, subset):
        """Decode the next batch of clip candidates during the current update."""
        choices = self.choices(subset)
        if self.pool and choices:
            preview = random.Random()
            preview.setstate(self.rng.getstate())
            self.submit(subset, self.propose_paths(preview, subset, self.prefetch))

    def close(self):
        if self.pool:
            self.pool.shutdown(cancel_futures=True)

    def sample(self, subset, *, max_attempts=64, frames_per_world=3):
        rng = self.rng
        choices = self.choices(subset)
        if not choices:
            raise SampleExhausted(f"No loadable assets in {subset}")
        paths = self.propose_paths(rng, subset, max_attempts)
        remaining = max_attempts
        for index, path in enumerate(paths):
            if remaining <= 0:
                break
            if path in self.rejected_assets:
                continue
            self.submit(subset, paths[index:index + self.prefetch])
            if subset == "contour_layers":
                key = subset + "/" + "+".join(path)
            elif subset in ("vto", "dlayers"):
                key = subset + "/" + path.name
            else:
                key = path.relative_to(self.root).as_posix()
            physics = self.physics()
            record = {"clip": key, **asdict(physics)}
            try:
                future = self.pending.pop((subset, path), None)
                started = time.perf_counter()
                try:
                    clip = self.load(subset, path) if future is None else future.result()
                finally:
                    self.loader_wait_s += time.perf_counter() - started
            except (OSError, ValueError) as error:
                self.rejected_assets.add(path)
                remaining -= 1
                if self.log:
                    self.log({**record, "accepted": False, "error": str(error)})
                continue
            count = min(frames_per_world, remaining)
            if not count:
                break
            try:
                probe = physics.probe(clip)
            except (ValueError, RuntimeError) as error:
                if isinstance(error, RuntimeError) and "Invalid model array" not in str(error):
                    raise
                remaining -= 1
                if self.log:
                    self.log({**record, "accepted": False, "error": str(error)})
                continue
            last = len(clip.positions) - 3
            near = sorted(f for f in self.hints.get(key, ()) if 1 <= f <= last)
            frames = set()
            for _ in range(count):
                remaining -= 1
                if subset == "contour_layers":
                    clip.outer_offset = rng.uniform(0, 0.02)
                    frame = 0
                    record["outer_offset_m"] = clip.outer_offset
                else:
                    candidates = [f for f in near if f not in frames]
                    frame = rng.choice(candidates) if candidates and rng.random() < 0.85 else rng.randint(1, last)
                    frames.add(frame)
                try:
                    check = probe(frame)
                except (ValueError, RuntimeError) as error:
                    if isinstance(error, RuntimeError) and "Invalid model array" not in str(error):
                        raise
                    if self.log:
                        self.log({**record, "frame": frame, "accepted": False, "error": str(error)})
                    continue
                contacts = check.get("interlayer_contacts", check["object_contacts"])
                accepted = check["status"] == 0 and contacts > 0
                if self.log:
                    self.log({**record, **check, "accepted": accepted})
                if accepted:
                    for future in self.pending.values():
                        future.cancel()
                    self.pending.clear()
                    return AcceptedSample(key, physics, check, probe)
        for future in self.pending.values():
            future.cancel()
        self.pending.clear()
        raise SampleExhausted(f"No accepted contact in {max_attempts} proposals for {subset}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--hint", action="append", default=[])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--samples-per-subset", type=int, default=4)
    args = parser.parse_args()
    sampler = OnlineClothTransformer(
        args.root, seed=args.seed, hints=args.hint, log=lambda row: print(json.dumps(row), flush=True))
    for _ in range(args.samples_per_subset):
        for subset in SUBSETS:
            sampler.sample(subset, max_attempts=120)


if __name__ == "__main__":
    main()
