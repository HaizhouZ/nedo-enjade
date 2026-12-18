"""Compare only common trial states, count failures separately. Counts precede summary statistics."""

import csv
import json
import sys
from pathlib import Path
import numpy as np
from report import load, meta

arms = ("generic", "physics")


def sphere(arm, k):
    p = Path(arm, f"sphere/weights_{k:06d}.csv")
    if not p.exists():
        return
    tables = {}
    with p.open() as f:
        for row in csv.DictReader(f):
            frame = int(row["frame"])
            assert float(row["max_init_error_m"]) < 1e-6
            row["valid"] = row["valid"] == "True"
            tables.setdefault(frame, {})[int(row["outer"])] = row
    if (
        len(tables) != 60
        or sum(15 in x or not x[max(x)]["valid"] for x in tables.values()) != 60
    ):
        return
    return tables


def compare(k, bench, states, iters):
    if not all(states):
        return
    a, b = states
    assert a.keys() == b.keys()
    if bench == "val":
        for key in a:
            assert meta(a[key][min(a[key])]) == meta(b[key][min(b[key])]), (
                key,
                "validation frames differ",
            )
    for it in iters:
        valid = [
            {key for key, rows in run.items() if rows.get(it, {}).get("valid")}
            for run in states
        ]
        both = sorted(valid[0] & valid[1])
        metrics = {}
        for field in ("force_rms_N", "net_N", "soc_J"):
            x, y = [
                np.array([float(run[key][it][field]) for key in both]) for run in states
            ]
            if not len(x):
                continue
            metrics[field] = dict(
                generic_p50=float(np.median(x)),
                physics_p50=float(np.median(y)),
                generic_p90=float(np.percentile(x, 90)),
                physics_p90=float(np.percentile(y, 90)),
                lower_with_physics=int((y < x).sum()),
                tied=int((y == x).sum()),
            )
        print(
            k,
            bench,
            it,
            "success",
            *(len(v) for v in valid),
            "paired",
            len(both),
            "of",
            len(a),
            *[
                field + ": " + str([float(f"{v:.4g}") for v in d.values()])
                for field, d in metrics.items()
            ],
        )
        yield dict(
            step=k,
            benchmark=bench,
            outer=it,
            attempts=len(a),
            valid_generic=len(valid[0]),
            valid_physics=len(valid[1]),
            paired=len(both),
            metrics=metrics,
        )


def speed(arm, maxstep):
    items = [
        r
        for r in map(json.loads, Path(arm, "run/train.jsonl").read_text().splitlines())
        if r["step"] <= maxstep
    ]
    n = items[-1]["step"]
    w = np.diff([0] + [r["step"] for r in items])
    t = sum(i / r["steps_per_s"] for i, r in zip(w, items))
    valid = sum(i * r["backprop_fraction"] * 16 for i, r in zip(w, items))
    print(
        arm,
        n,
        "training loop steps/s",
        round(n / t, 2),
        "eligible samples/s",
        round(valid / t, 2),
        "valid%",
        round(valid / n * 6.25, 3),
        "skipped",
        sum(r["skipped_updates"] for r in items),
    )
    return dict(
        step=n,
        training_loop_s=t,
        training_steps_per_s=n / t,
        valid_samples_per_s=valid / t,
        valid_fraction=valid / (n * 16),
        peak_torch_GiB=items[-1]["torch_peak_GiB"],
    )


if __name__ == "__main__":
    k = int(sys.argv[1]) if len(sys.argv) > 1 else 6000
    timings = {a: speed(a, k) for a in arms}
    results = list(
        compare(
            k, "val", [load(Path(a, "validation"), k) for a in arms], (1, 5, 15, 50)
        )
    )
    results += list(compare(k, "sphere", [sphere(a, k) for a in arms], (1, 5, 15)))
    if len(results) == 7:
        out = Path(f"paired_{k:06d}.json")
        out.with_suffix(".tmp").write_text(
            json.dumps(dict(timings=timings, results=results), indent=2)
        )
        out.with_suffix(".tmp").replace(out)
