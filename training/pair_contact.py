"""NeDO-only FB extension. Activate before importing enjade."""
import os
from pathlib import Path
import sys

import numpy as np


def activate(root=None):
    root = Path(__file__).resolve().parents[1] / ".enjade-training" if root is None else Path(root).resolve()
    if not (root / "ready").exists():
        raise RuntimeError("Build the pair-contact kernels with training/build_pair_contact.py")
    if "enjade" in sys.modules and not Path(sys.modules["enjade"].__file__).is_relative_to(root):
        raise RuntimeError("Activate the pair-contact kernels before importing enjade")
    sys.path.insert(0, str(root / "src"))
    os.environ["VERTEX_NATIVE_DIR"] = str(root / "build/native")
    os.environ["VERTEX_KERNEL_LIBRARY"] = str(root / "build/native/artifacts")


def configure(contact, clip, cfg):
    if not hasattr(contact, "pair_table") or cfg.solver.linesearch:
        raise RuntimeError("Pair friction requires NeDO cloth FB kernels and disabled line search")
    mu = np.asarray(clip.friction_pairs, dtype=np.float32)
    n = len(clip.fixed) + 1
    if mu.shape != (n, n) or not np.array_equal(mu, mu.T) or not np.all(np.isfinite(mu) & (mu >= 0)):
        raise ValueError("Invalid symmetric friction table")
    if not 50 <= clip.fb_scale <= 150:
        raise ValueError("Invalid FB scale")
    parts = np.repeat(np.arange(n-1, dtype=np.int32), [len(m.vertices) for m, _, _ in clip.fixed])
    contact.pair_table = tuple(np.concatenate(([n], parts, mu.ravel().view(np.int32))).tolist())
    contact.fb_scale = clip.fb_scale
