"""Summarize stored results only. No model loading, inference or physics."""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def amplitude(run):
    # training/nedo_fb/fb.py: [slope, moved, balance, total, trial rms, post rhs rms].
    # The file contains filtered finite rows, not exactly 8 rows per update.
    folder = ROOT / run / "run"
    rows = np.fromfile(folder / "trial.bin", dtype=np.float32).reshape(-1, 6)
    assert np.isfinite(rows).all()
    logs = [
        json.loads(line) for line in (folder / "train.jsonl").read_text().splitlines()
    ]
    assert logs[-1]["step"] == 6000
    # A retained trial is not necessarily an optimizer update. Check its count
    # against the interval statistics, which can exclude non-finite backwards.
    expected = sum(
        round((r["step"] - s) * 8 * r["backprop_fraction"])
        for r, s in zip(logs, [0] + [r["step"] for r in logs[:-1]])
    )
    assert expected == len(rows), (run, expected, len(rows))
    slope, q = rows[:, [0, 2]].astype(np.float64).T
    pos = (slope < 0) & (q > slope)
    # For q(t d) = t*slope + t^2*(q-slope), ratio = 1/t_min.
    ratio = 2 * (q[pos] - slope[pos]) / -slope[pos]
    assert np.array_equal(ratio > 2, q[pos] > 0)
    return {
        "valid_rows": len(rows),
        "slope_nonnegative": int((slope >= 0).sum()),
        "descending_with_unresolved_or_nonpositive_curvature": int(
            ((slope < 0) & (q <= slope)).sum()
        ),
        "eligible": len(ratio),
        "fraction_below_half": float((ratio < 0.5).mean()),
        "fraction_above_double": float((ratio > 2).mean()),
        "ratio_p05_p50_p95": np.percentile(ratio, [5, 50, 95]).tolist(),
    }


def response(run):
    d = json.loads((ROOT / "readout/zero_limit.json").read_text())[run]["torch.float64"]
    x = np.asarray(d["A_load_per_vertex_N"])
    u = np.asarray(d["A_x_um"])
    c = np.asarray(d["A_centered_x_um"])
    ids = [x.tolist().index(f) for f in [1e-6, 1e-3, 1e-1]]
    np.testing.assert_allclose(np.diff(u[ids]), np.diff(c[ids]), rtol=1e-12)
    return {
        "gradient_N": x[ids].tolist(),
        "original_x_um": u[ids].tolist(),
        "centered_x_um": c[ids].tolist(),
        "centered_magnitude_ratios": abs(c[ids][1:] / c[ids][:-1]).tolist(),
    }


if __name__ == "__main__":
    result = {
        "quadratic_direction_only": {
            k: amplitude(k) for k in ("plain", "plainlog", "vlog", "vlog2")
        },
        "zero_history_uniform_input": {k: response(k) for k in ("plain", "plainlog")},
    }
    print(json.dumps(result, indent=2, allow_nan=False))
