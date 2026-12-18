"""Report only identical held-out starts and only trial measurements."""

import csv
import json
import statistics as stats
from pathlib import Path
from watch import ROOT, RUNS, SEEDS, MILESTONES, val, trajectory


def pct(a, p):
    if not a:
        return None
    a = sorted(a)
    k = (len(a) - 1) * p
    return a[int(k)] * (1 - k % 1) + a[min(int(k) + 1, len(a) - 1)] * (k % 1)


def inputs(r):
    return r["clip"], r["frame"], r["fingerprint"], r["target_sha"], r["hz"]


def paired(step):
    all_runs = {}
    for name in RUNS:
        cases = {}
        for seed in SEEDS:
            path = val(name, step, seed)
            if not path.is_file():
                return
            obj = json.loads(path.read_text())
            assert (
                obj["step"],
                obj["model"],
                obj["seed"],
                obj["hz"],
                obj["iterations"],
            ) == (step, name, seed, 300, 50)
            for r in obj["records"]:
                key = (seed, r["family"])
                case = cases.setdefault(key, {})
                assert r["outer"] not in case
                case[r["outer"]] = r
        assert len(cases) == 27
        all_runs[name] = cases
    for name, cases in all_runs.items():
        assert cases.keys() == all_runs["base"].keys()
        for key, x in cases.items():
            base = all_runs["base"][key]
            assert inputs(x[min(x)]) == inputs(base[min(base)]), (
                name,
                key,
                "different initial or target",
            )
            assert all(inputs(t) == inputs(x[min(x)]) for t in x.values())
            assert max(x) == 50 or not x[max(x)]["valid"]
    return all_runs


def emit(path, rows):
    if not rows:
        return
    temp = path.with_suffix(".tmp")
    with temp.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def summary():
    path = ROOT / "analysis"
    path.mkdir(exist_ok=True)
    entries = []
    failures = []
    trials = []
    for step in MILESTONES:
        runs = paired(step)
        if not runs:
            continue
        for name, cases in runs.items():
            for (seed, fam), case in cases.items():
                r = case[max(case)]
                if not r["valid"]:
                    failures.append(
                        dict(
                            step=step,
                            model=name,
                            seed=seed,
                            family=fam,
                            outer=r["outer"],
                            status=r.get("status"),
                            geometry=r.get("geometry_failure", False),
                            diagnostic=r.get("diagnostic"),
                        )
                    )
                for k, row in case.items():
                    trials.append(
                        dict(
                            step=step,
                            model=name,
                            seed=seed,
                            family=fam,
                            frame=row["frame"],
                            outer=k,
                            valid=row["valid"],
                            force_rms_N=row.get("force_rms_N"),
                            net_N=row.get("net_N"),
                            soc_J=row.get("soc_J"),
                            step_m=row.get("step_m"),
                            slope_J=row.get("slope_J"),
                        )
                    )
        for outer in (1, 5, 15, 30, 50):
            shared = {
                key
                for key in runs["base"]
                if all(s[key].get(outer, {}).get("valid") for s in runs.values())
            }
            for name, cases in runs.items():
                valid = [
                    c[outer] for c in cases.values() if c.get(outer, {}).get("valid")
                ]
                common = [cases[key][outer] for key in sorted(shared)]
                stats1 = dict(
                    step=step,
                    model=name,
                    outer=outer,
                    finished=len(valid),
                    common=len(shared),
                )
                for label, subset in (("valid", valid), ("paired", common)):
                    for metric in ("force_rms_N", "net_N", "soc_J"):
                        vals = [v[metric] for v in subset]
                        stats1.update(
                            {
                                label + "_" + k + "_" + metric: pct(vals, q)
                                for k, q in [("p50", 0.5), ("p90", 0.9), ("max", 1.0)]
                            }
                        )
                stats1["wins_over_base"] = sum(
                    cases[key][outer]["force_rms_N"]
                    < runs["base"][key][outer]["force_rms_N"]
                    for key in shared
                )
                stats1["tail41_50_N"] = (
                    pct(
                        [
                            stats.median(
                                cases[key][i]["force_rms_N"] for i in range(41, 51)
                            )
                            for key in shared
                        ],
                        0.5,
                    )
                    if outer == 50
                    else None
                )
                entries.append(stats1)
    emit(path / "heldout.csv", entries)
    emit(path / "failures.csv", failures)
    emit(path / "trials.csv", trials)
    training = []
    for name in RUNS:
        rows = trajectory(ROOT / name / "run/train.jsonl")
        totals = {}
        last = 0
        for r in rows:
            n = r["step"] - last
            last = r["step"]
            for d in ("all", r["source"]):
                rec = totals.setdefault(
                    d, dict(step=0, seconds=0, skips=0, success=0, fail=0, desc=0)
                )
                rec["step"] += n
                rec["seconds"] += n / r["steps_per_s"]
                rec["skips"] += r["skipped_updates"]
                rec["success"] += r["accepted_fraction"] * n
                rec["fail"] += r["geometry_failure_fraction"] * n
                rec["desc"] += r["descent_fraction"] * n
        for scene, row in totals.items():
            n = row["step"]
            training.append(
                dict(
                    model=name,
                    scene=scene,
                    steps=n,
                    updates=n - row["skips"],
                    skips=row["skips"],
                    successful_samples=round(8 * row["success"]),
                    rate=n / row["seconds"],
                    pct_backprop=row["success"] * 100 / n,
                    pct_geometry_failure=row["fail"] * 100 / n,
                    pct_rhs_decrease=row["desc"] * 100 / n,
                )
            )
    emit(path / "training.csv", training)
    return entries


if __name__ == "__main__":
    data = summary()
    if data:
        print(
            "step model outer valid common paired_RMS_mN paired_P90_mN paired_net_N paired_SOC_uJ"
        )
        for x in data:
            if x["step"] == data[-1]["step"] and x["outer"] in (15, 50):
                print(
                    x["step"],
                    x["model"],
                    x["outer"],
                    x["finished"],
                    x["common"],
                    *[
                        f"{x[k] * c:.4g}" if x[k] is not None else "n/a"
                        for k, c in [
                            ("paired_p50_force_rms_N", 1000),
                            ("paired_p90_force_rms_N", 1000),
                            ("paired_p50_net_N", 1),
                            ("paired_p50_soc_J", 1e6),
                        ]
                    ],
                )
