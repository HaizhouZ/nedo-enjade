"""Within-run changes on the paired fixed starts. Reuses eval records only."""

import csv
from pathlib import Path

import numpy as np

from report import load, meta, save


def rotations(job, step):
    p = Path(job) / "sphere" / f"weights_{step:06}.csv"
    if not p.exists():
        return
    with p.open() as f:
        rows = list(csv.DictReader(f))
    if not rows or rows[-1]["valid"] not in {"True", "False"}:
        return
    assert all(float(r["max_init_error_m"]) == 0 for r in rows)
    last = {
        int(r["frame"]): r for r in rows if r["outer"] == "15" or r["valid"] == "False"
    }
    if sorted(last) != list(range(605, 1201, 10)):
        return
    return {k: r for k, r in last.items() if r["valid"] == "True"}


def validation(job, step):
    data = load(Path(job) / "validation", step)
    if data is None:
        return
    ref = load(Path("observed/validation"), 6000)
    assert data.keys() == ref.keys()
    assert all(meta(r) == meta(ref[k][1]) for k, v in data.items() for r in v.values())
    return {k: v[50] for k, v in data.items() if v.get(50, {}).get("valid")}


def main():
    result = []
    for job in ("static", "single", "observed", "repeat"):
        for test, getter, total in [
            ("sphere15", rotations, 60),
            ("val50", validation, 27),
        ]:
            ref = getter(job, 6000)
            for step in range(50000, 500001, 50000):
                end = getter(job, step)
                if end is None:
                    continue
                common = sorted(ref.keys() & end.keys())
                for key, unit, mul in [
                    ("force_rms_N", "mN", 1000),
                    ("net_N", "N", 1),
                    ("soc_J", "uJ", 1e6),
                ]:
                    row = {
                        "model": job,
                        "test": test,
                        "metric": key,
                        "unit": unit,
                        "step": step,
                        "total": total,
                        "valid6000": len(ref),
                        "valid": len(end),
                        "paired": len(common),
                    }
                    if common:
                        x, y = [
                            np.array([float(d[k][key]) * mul for k in common])
                            for d in [ref, end]
                        ]
                        row.update(
                            improved=int((y < x).sum()),
                            p50_6000=np.median(x),
                            p50=np.median(y),
                            p90_6000=np.percentile(x, 90),
                            p90=np.percentile(y, 90),
                        )
                    else:
                        row.update(
                            improved=0, p50_6000=None, p50=None, p90_6000=None, p90=None
                        )
                    result.append(row)
                    if key == "force_rms_N":
                        print(
                            job,
                            test,
                            step,
                            len(end),
                            len(common),
                            row["improved"],
                            row["p50"],
                            row["p90"],
                        )
    if result:
        save("trajectory.csv", result)


if __name__ == "__main__":
    main()
