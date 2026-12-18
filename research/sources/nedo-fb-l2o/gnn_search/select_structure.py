"""Retrospective selection within one mathematically checked graph family.
All forward tests are structurally defined. No trained action is used."""

import csv
from pathlib import Path


def read(filename):
    with Path(filename).open() as fp:
        return list(csv.DictReader(fp))


def select():
    real = {(r["share"], float(r["power"])): r for r in read("sharing.csv")}
    rows = []
    for q in read("properties.csv"):
        if q["admitted"] != "True" or (q["aggregate"], q["readout"], q["unit"]) != (
            "symmetric",
            "local2",
            "review2",
        ):
            continue
        v = real[(q["share"], float(q["power"]))]
        # Source-only and receiver-only are useful controls. Both drop the pair interaction.
        pair = q["share"] not in ("source", "receiver")
        row = {
            k: q[k] for k in ["id", "parameters", "share", "power", "swap", "weakest"]
        }
        row.update(
            pair=pair,
            real=v["all_ratio"],
            split16=v["train"],
            split8=v["val"],
            least_rank=v["single_min"],
            min_ratio=min(float(q["weakest"]), float(v["all_ratio"])),
        )
        rows.append(row)
    rows.sort(
        key=lambda v: (not v["pair"], -float(format(v["min_ratio"], ".9g")), v["id"])
    )
    with open("shortlist.csv", "w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    assert {v["id"] for v in rows[:2]} == {
        "13850cdd80138bbccc7d",
        "57c0075d872cf21db1e9",
    }
    print(
        "certified form",
        len(rows),
        "two-ended edge program count",
        sum(r["pair"] for r in rows),
    )
    for v in rows:
        if v["swap"] == "True":
            print(v["id"], v["share"], v["power"], v["least_rank"], v["min_ratio"])


if __name__ == "__main__":
    select()
