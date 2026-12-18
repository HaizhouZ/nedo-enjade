"""Read topology-matched enjade teacher history without constructing a solver."""

from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path

import numpy as np


class EnjadeTreeDataset:
    def __init__(self, directory, *, family, split, cache_size=16):
        root = Path(directory)
        with (root / "manifest.jsonl").open() as stream:
            self.records = [
                (root / row["file"], row) for row in map(json.loads, stream)
                if "file" in row and row["family"] == family and row["split"] == split
            ]
        if not self.records:
            raise ValueError(f"No {family} {split} branches in {directory}")
        self.load = lru_cache(maxsize=cache_size)(self._load)
        grouped = defaultdict(list)
        for path, row in self.records:
            grouped[row.get("source_clip", family)].append((path, row))
        self.groups = list(grouped.values())

    @staticmethod
    def _load(path):
        with np.load(path, allow_pickle=False) as archive:
            return {key: archive[key] for key in archive.files if key != "metadata"}

    def contact_windows(self, *, steps, all_parts=False):
        """Yield contiguous accepted contact windows and their native force history."""
        if steps < 1:
            raise ValueError("Window length must be positive")
        for path, meta in self.records:
            if meta["contact_frames"] < steps:
                continue
            if all_parts and meta.get("longest_all_part_contact_run", steps) < steps:
                continue
            data = self.load(path)
            active = data["contact_count"][1:] > 0
            if all_parts:
                pairs = data["part_contact_count"][1:]
                active &= ((pairs.sum(axis=1) + pairs.sum(axis=2)) > 0).all(axis=1)
            totals = np.concatenate(([0], np.cumsum(active)))
            for start in np.flatnonzero(totals[steps:] - totals[:-steps] == steps):
                end = start + steps
                yield {
                    "clip": path.name, "start": int(start), "dt": meta["dt"],
                    "positions": data["positions"][start:end + 1],
                    "velocities": data["velocities"][start:end + 1],
                    "rhs_positions": data["rhs_positions"][start:end],
                    "rhs_history": data["rhs_history"][start:end],
                    "part_contact_count": data["part_contact_count"][start + 1:end + 1],
                }

    def sample_batch(self, rng, batch_size):
        """Sample recorded, committed contact steps within one topology family."""
        if batch_size < 1:
            raise ValueError("Batch size must be positive")
        names, states = [], []
        faces, part_ids, pinned = None, None, None
        group = self.groups[int(rng.integers(len(self.groups)))]
        for index in rng.integers(len(group), size=batch_size):
            path, meta = group[index]
            data = self.load(path)
            frame = int(rng.choice(np.flatnonzero(data["contact_count"] > 0)))
            if faces is None:
                faces, part_ids, pinned = (data[name] for name in ("triangles", "part_ids", "pinned"))
            elif not np.array_equal(faces, data["triangles"]):
                raise ValueError(f"Mismatched topology in family {meta['family']}")
            names.append(path.name)
            states.append({
                "positions": data["positions"][frame - 1],
                "velocities": data["velocities"][frame - 1],
                "next_positions": data["positions"][frame],
                "next_velocities": data["velocities"][frame],
                "rhs_positions": data["rhs_positions"][frame - 1],
                "rhs_history": data["rhs_history"][frame - 1],
                "rest": data["rest"],
                "targets": data["targets"][frame - 1] if "targets" in data else data["rest"],
                "dt": np.float32(meta["dt"]),
                "gap": np.float32(meta["physics"]["gap"]),
                "fb_width": np.float32(meta["physics"]["fb_width"]),
                "part_thickness": np.asarray([p["thickness"] for p in meta["materials"]], dtype=np.float32)
                if "materials" in meta else np.array([1e-5 if data["pinned"][data["part_ids"] == part].all()
                               else meta["physics"]["thickness"]
                               for part in np.unique(data["part_ids"])], dtype=np.float32),
            })
        return {
            **{name: np.stack([state[name] for state in states]) for name in states[0]},
            "triangles": faces, "part_ids": part_ids, "pinned": pinned, "clips": names,
        }
