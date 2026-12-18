"""Select on properties only. Never load any optimizer, model or training trace."""

import csv
import hashlib
import json
from pathlib import Path


def read(name):
    return [
        json.loads(l)
        for f in sorted(Path(".").glob(name))
        for l in f.read_text().splitlines()
    ]


def rank():
    test = {d["id"]: d for d in read("stress-*.jsonl")}
    entries = read("epoch[01234]-*.jsonl")
    assert len(entries) == len(test) == len({x["id"] for x in entries})
    rows = []
    for a in entries:
        (code,) = Path(".").glob(f"epoch?/{a['id']}.py")
        assert hashlib.sha256(code.read_bytes()).hexdigest()[:20] == a["id"]
        provenance = json.loads(code.with_suffix(".json").read_text())
        s = a["spec"]
        t = test[a["id"]]
        reasons = a["failed"][:]
        if max(t["lip_x"], t["lip_h"]) > 1 + 1.0e-5:
            reasons.append("derivative")
        if a["kink"] > 1.0e-4:
            reasons.append("kink")
        if s["context"] != "material" or s["history"] != "both":
            reasons.append("ablation")
        spectra = t["spectra"]
        if any(v["rank"] < a["dim"] for v in spectra.values()):
            reasons.append("rank_loss")
        ratios = {k: v["ratio"] for k, v in spectra.items()}
        rows.append(
            dict(
                id=a["id"],
                program=str(code),
                parent=provenance["parent"],
                author=provenance["author"],
                generation=provenance["generation"],
                admitted=not reasons,
                failed=" ".join(reasons),
                parameters=a["dim"],
                **dict(
                    s,
                    swap=s.get("swap", ""),
                    share=s.get("share", "full"),
                    power=s.get("power", 1),
                ),
                weakest=min(ratios.values()),
                **ratios,
                **{
                    k: a[k]
                    for k in (
                        "gain_min",
                        "gain_max",
                        "disk_error",
                        "past_gain",
                        "eq_error",
                        "kink",
                    )
                },
                lip_x=t["lip_x"],
                lip_h=t["lip_h"],
            )
        )
    # One criterion for survivors: worst conditioning of all eight independent excitation suites.
    # Treat numerical ties to 10 significant digits as ties. Break by lexical id.
    rows.sort(
        key=lambda x: (
            not x["admitted"],
            -float("{:.10g}".format(x["weakest"])),
            x["id"],
        )
    )
    return rows


if __name__ == "__main__":
    rows = rank()
    with Path("properties.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("programs", len(rows), "admitted", sum(r["admitted"] for r in rows))
    for r in rows[:8]:
        print(r["id"], r["readout"], r["unit"], r["swap"], r["weakest"])
    d = read("epoch[01234]-*.jsonl")
    print(
        "initial screen",
        sum(r["correct"] for r in d),
        "peak worker KiB",
        max(r["rss_kib"] for r in d),
    )
    print(
        "real worker counts",
        [
            (w, len({r["core"] for r in read("epoch[01234]-" + w + ".jsonl")}))
            for w in ["local", "remote"]
        ],
    )
