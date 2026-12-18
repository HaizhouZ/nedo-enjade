"""Pair only pre-existing held-out starts, including failed proposals."""

from pathlib import Path
import sys, json, csv
import numpy as np

seeds = (317, 7421, 2511)


def load(root, step):
    states = {}
    for seed in seeds:
        path = Path(root)
        if seed != 317:
            path = path / f"seed{seed}"
        path = path / f"{step:06d}.json"
        if not path.exists():
            return None
        packet = json.loads(path.read_text())
        assert (
            packet["seed"] == seed
            and packet["step"] == step
            and packet["iterations"] == 50
        )
        for r in packet["records"]:
            k = (seed, r["family"])
            rows = states.setdefault(k, {})
            assert r["outer"] not in rows
            rows[r["outer"]] = r
    assert len(states) == 27
    return states


def meta(row):
    return tuple(row[t] for t in ("clip", "frame", "fingerprint", "target_sha", "hz"))


def save(name, rows):
    with open(name, "w") as f:
        table = csv.DictWriter(f, fieldnames=list(rows[0]))
        table.writeheader()
        table.writerows(rows)


def evaluate(names):
    tests = {
        "gain6": load("../nedo-fb-gain-ablation/base/validation", 6000),
        "dual10": load("ref/two_head", 10000),
        "dual500": load("ref/two_head", 500000),
    }
    tests["dual500_half"] = load("ref/two_head@0.5",500000)
    for n in names:
        tests[n] = load(n + "/validation", 6000)
        tests[n + "_half"] = load(n+"/trial@0.5",6000)
        tests[n + "_permute"] = load(n + "/permute", 6000)
        tests[n + "_nohist"] = load(n + "/no_history", 6000)
    tests = {n: v for n, v in tests.items() if v}
    initial = {k: meta(r[1]) for k, r in tests["gain6"].items()}
    entries = []
    summary = []
    paired = []
    for name, d in tests.items():
        assert d.keys() == initial.keys()
        for k, rows in d.items():
            assert all(meta(t) == initial[k] for t in rows.values())
            assert max(rows) == 50 or not rows[max(rows)]["valid"]
            for it, v in rows.items():
                entries.append(
                    dict(
                        model=name,
                        seed=k[0],
                        family=k[1],
                        frame=v["frame"],
                        outer=it,
                        **{
                            key: v.get(key)
                            for key in [
                                "force_rms_N",
                                "net_N",
                                "soc_J",
                                "step_m",
                                "valid",
                                "status",
                                "geometry_failure",
                                "fingerprint",
                                "target_sha",
                            ]
                        },
                    )
                )
        for it in (1, 5, 15, 50):
            vals = [row[it] for row in d.values() if row.get(it, {}).get("valid")]
            r = dict(model=name, outer=it, n=len(vals))
            for label in ("force_rms_N", "net_N", "soc_J"):
                if vals:
                    for p in [50, 90, 100]:
                        r[f"{label}_p{p}"] = np.percentile([x[label] for x in vals], p)
                else:
                    for p in [50, 90, 100]:
                        r[f"{label}_p{p}"] = None
            print(
                name,
                it,
                len(vals),
                *[f"{v:.4g}" if v is not None else "-" for v in list(r.values())[3:7]],
            )
            summary.append(r)
        print(
            "failed",
            [(k, max(row)) for k, row in d.items() if not row[max(row)]["valid"]],
        )
        for a, A in tests.items():
            if a == name or (name not in names and not name.endswith("_half")):
                continue
            for it in (1, 5, 15, 50):
                pairs = [
                    (r[it]["force_rms_N"], A[k][it]["force_rms_N"])
                    for k, r in d.items()
                    if r.get(it, {}).get("valid") and A[k].get(it, {}).get("valid")
                ]
                if not pairs:
                    continue
                x, y = np.array(pairs).T
                paired.append(
                    dict(
                        model=name,
                        ref=a,
                        outer=it,
                        n=len(x),
                        wins=sum(x < y),
                        median_N=np.median(x),
                        ref_median_N=np.median(y),
                        max_N=max(x),
                        ref_max_N=max(y),
                    )
                )
    save("trials.csv", entries)
    save("summary.csv", summary)
    if paired:
        save("matched.csv", paired)


def train_stats(names):
    for name in ["../nedo-fb-gain-ablation/base"] + names:
        logs = [
            json.loads(s)
            for s in Path(name, "run/train.jsonl").read_text().splitlines()
            if json.loads(s)["step"] <= 6000
        ]
        w = np.diff([0] + [r["step"] for r in logs])
        print(
            name,
            logs[-1]["step"],
            "steps/s incl warmup",
            round(sum(w) / sum(n / r["steps_per_s"] for n, r in zip(w, logs)), 1),
            "eligible",
            sum(r["backprop_fraction"] * n * 8 for r, n in zip(logs, w)),
            "geometry rejections",
            sum(r["geometry_failure_fraction"] * n * 8 for r, n in zip(logs, w)),
            "skips",
            sum(r["skipped_updates"] for r in logs),
        )


if __name__ == "__main__":
    evaluate(sys.argv[1:])
    train_stats(sys.argv[1:])
