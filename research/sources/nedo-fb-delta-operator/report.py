"""Pair only pre-existing held-out starts, including failed proposals."""

from pathlib import Path
import json, csv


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
