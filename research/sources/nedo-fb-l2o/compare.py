"""Fixed paired comparison. Include failures explicitly. RMS statistics use surviving trials."""

import csv
import itertools
import json
import sys
from pathlib import Path

import numpy as np

from report import load, meta, save

names = ["static", "single", "observed", "repeat"]
step = int(sys.argv[1]) if len(sys.argv) > 1 else 6000


def sphere(path):
    with open(path) as f:
        groups = {}
        for x in csv.DictReader(f):
            assert float(x["max_init_error_m"]) == 0
            groups.setdefault(int(x["frame"]), {})[int(x["outer"])] = dict(
                valid=x["valid"] == "True",
                **{k: float(x[k]) for k in ["force_rms_N", "soc_J", "net_N"] if x[k]},
            )
    assert list(groups) == list(range(605, 1201, 10))
    assert all(
        (max(rows) == 15 or not rows[max(rows)]["valid"]) for rows in groups.values()
    )
    return groups


S = {name: sphere(Path(name) / "sphere" / f"weights_{step:06d}.csv") for name in names}
S["bb"] = sphere("sphere_bb.csv")
if step == 6000:
    S["disable_at_eval"] = sphere("sphere_frozen_observed.csv")
V = {name: load(Path(name) / "validation", step) for name in names}
base = load("../nedo-fb-gain-ablation/base/validation", 6000)
for db in V.values():
    assert db.keys() == base.keys()
    for k, records in db.items():
        assert all(meta(row) == meta(base[k][1]) for row in records.values())
        assert max(records) == 50 or not records[max(records)]["valid"]
summary = []
paired = []
failure = []
for exp, tests, its in [("rotation", S, [1, 5, 15]), ("validation", V, [15, 50])]:
    for name, db in tests.items():
        for k, rows in db.items():
            if not rows[max(rows)]["valid"]:
                failure.append(
                    {"test": exp, "model": name, "source": k, "outer": max(rows)}
                )
        for it in its:
            keep = {k: d[it] for k, d in db.items() if d.get(it, {}).get("valid")}
            row = {
                "test": exp,
                "model": name,
                "outer": it,
                "valid": len(keep),
                "total": len(db),
            }
            for key, mul, label in [
                ("force_rms_N", 1e3, "rms_mN"),
                ("net_N", 1, "net_N"),
                ("soc_J", 1e6, "soc_uJ"),
            ]:
                for p in [50, 90, 100]:
                    row[f"{label}_p{p}"] = (
                        np.percentile([v[key] * mul for v in keep.values()], p)
                        if keep
                        else None
                    )
            summary.append(row)
            if it == its[-1]:
                print(
                    exp,
                    name,
                    it,
                    len(keep),
                    *[
                        round(row[k], 5) if row[k] is not None else "-"
                        for k in ("rms_mN_p50", "rms_mN_p90", "net_N_p50", "soc_uJ_p50")
                    ],
                )
    for a, b in itertools.combinations(tests, 2):
        for it in its:
            common = [
                k
                for k in tests[a]
                if all(tests[name][k].get(it, {}).get("valid") for name in (a, b))
            ]
            for key in ("force_rms_N", "net_N", "soc_J"):
                if not common:
                    continue
                x, y = [
                    np.array([tests[name][k][it][key] for k in common])
                    for name in (a, b)
                ]
                paired.append(
                    {
                        "test": exp,
                        "outer": it,
                        "left": a,
                        "right": b,
                        "metric": key,
                        "n": len(x),
                        "left_lower": int(sum(x < y)),
                        "ties": int(sum(x == y)),
                        "median_left": np.median(x),
                        "median_right": np.median(y),
                        "median_diff": np.median(x - y),
                    }
                )
save(f"summary_{step:06d}.csv", summary)
save(f"paired_{step:06d}.csv", paired)
if failure:
    save(f"failures_{step:06d}.csv", failure)
for name in names:
    logs = [
        json.loads(r)
        for r in (Path(name) / "run/train.jsonl").read_text().splitlines()
        if r.endswith("}") and json.loads(r)["step"] <= step
    ]
    w = np.diff([0] + [x["step"] for x in logs])
    print(
        name,
        "average updates/s",
        round(sum(w) / sum(n / r["steps_per_s"] for n, r in zip(w, logs)), 1),
        "geom fail",
        round(sum(n * 8 * r["geometry_failure_fraction"] for n, r in zip(w, logs))),
        "observed",
        round(
            sum(n * r["observed_response_fraction"] for n, r in zip(w, logs)) / sum(w),
            3,
        ),
        "skips",
        sum(r["skipped_updates"] for r in logs),
    )

if step >= 50000:
    from trajectory import main as paired_over_time

    paired_over_time()
