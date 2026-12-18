"""Summarize direct derivatives, keeping safety stops in the denominator."""

from pathlib import Path
from statistics import median
import json
from compare import emit
from watch import val

OUT = Path("analysis/cg")
results = []


def measure(rows, step, which):
    allowed = [r for r in rows if r["valid"]]
    reject = [r for r in rows if not r["valid"]]
    out = dict(
        step=step,
        subset=which,
        attempts=len(rows),
        accepted=len(allowed),
        larger_Q=sum(r["radial_Q_J"] < 0 for r in allowed),
        larger_total=sum(r["radial_L_J"] < 0 for r in allowed),
        smaller_total=sum(r["radial_L_J"] > 0 for r in allowed),
        flip=sum(r["radial_Q_J"] * r["radial_L_J"] < 0 for r in allowed),
        ratio_median=median(
            r["length_ratio"] for r in allowed if r["length_ratio"] is not None
        )
        if allowed
        else None,
        skipped=len(reject),
        skipped_smaller_Q=sum(r["radial_Q_J"] > 0 for r in reject),
    )
    results.append(out)
    print(*out.values())


for k in (6000, 50000):
    p = OUT / f"base-{k}-radial.jsonl"
    if not p.exists():
        continue
    data = [json.loads(t) for t in p.read_text().splitlines()]
    cases = {}
    for r in data:
        cases.setdefault((r["seed"], r["family"]), []).append(r)
    assert len(cases) == 27
    expected = {
        (seed, r["family"]): r
        for seed in (317, 7421, 2511)
        for r in json.loads(val("base", k, seed).read_text())["records"]
        if not r["valid"] or r["outer"] == 50
    }
    actual = {(s, f): rows[-1] for (s, f), rows in cases.items()}
    assert actual.keys() == expected.keys()
    mismatches = [
        key
        for key in expected
        if (expected[key]["valid"], expected[key]["outer"])
        != (actual[key]["valid"], actual[key]["outer"])
    ]
    print("audit/standard stopping mismatches", mismatches)
    print(
        "step group n valid Q_larger L_larger L_smaller sign_flip ratio_med fails fails_Q_smaller"
    )
    measure(data, k, "all")
    measure([r for r in data if r["outer"] == 1], k, "first")
    measure(
        [r for c in cases.values() if not c[-1]["valid"] for r in c], k, "failed_paths"
    )
    measure(
        [r for c in cases.values() if c[-1]["valid"] for r in c], k, "completed_paths"
    )
    measure(
        [c[-2] for c in cases.values() if not c[-1]["valid"] and len(c) >= 2],
        k,
        "before_failure",
    )
    measure([r for r in data if r["outer"] >= 41], k, "late")
if results:
    emit(OUT / "derivatives.csv", results)
