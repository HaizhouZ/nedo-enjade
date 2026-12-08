"""Locate VTO excerpts in their corresponding AMASS clips."""
import argparse
import json
from pathlib import Path

import numpy as np

from training.data import load_motions


def angular_distance(quaternions, first, second):
    dot = (quaternions[first, 1:22] * quaternions[second, 1:22]).sum(axis=-1)
    return 2 * np.arccos(np.clip(np.abs(dot), 0, 1))


def find_window(full, excerpt):
    stride = full.fps / excerpt.fps
    lag = 3
    samples = np.unique(np.rint(np.linspace(
        0, len(excerpt.rotations) - lag - 1, min(64, len(excerpt.rotations) - lag),
    )).astype(int))
    duration = (len(excerpt.rotations) - 1) / excerpt.fps
    span = int(round(duration * full.fps))
    last = len(full.rotations) - 1
    # Source clips may differ by rounding at the final boundary.
    if span > last + round(stride):
        raise ValueError(f"{full.name}: VTO clip is longer than its AMASS source")
    starts = np.rint(np.arange(max(0, int((last - span) / stride)) + 1) * stride).astype(int)
    offsets = np.rint(samples * stride).astype(int)
    end_offsets = np.rint((samples + lag) * stride).astype(int)
    candidate = angular_distance(full.rotations, np.minimum(starts[:, None] + offsets, last),
                                 np.minimum(starts[:, None] + end_offsets, last))
    reference = angular_distance(excerpt.rotations, samples, samples + lag)
    power = np.square(reference).sum()
    if power == 0:
        raise ValueError(f"{full.name}: stationary excerpt cannot be aligned")
    errors = np.sqrt(np.square(candidate - reference).sum(axis=(1, 2)) / power)
    best = int(errors.argmin())
    start = int(starts[best])
    rms = float(errors[best])
    if rms >= 0.8:
        raise ValueError(f"{full.name}: weak motion match (relative error {rms:.3f})")
    return {"source": "AMASS/CMU", "start_frame": start, "end_frame": min(last, start + span),
            "source_frames": len(full.rotations), "source_fps": full.fps,
            "vto_seconds": duration, "match_error": rms}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--amass", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = {}
    for full, excerpt in zip(load_motions(args.data, args.amass), load_motions(args.data, None), strict=True):
        if full.name != excerpt.name:
            raise ValueError(f"Motion IDs differ: {full.name}, {excerpt.name}")
        manifest[full.name] = (find_window(full, excerpt) if full.source == "AMASS/CMU" else
                               {"source": full.source,
                                "vto_seconds": (len(full.rotations) - 1) / full.fps})
    args.output.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
