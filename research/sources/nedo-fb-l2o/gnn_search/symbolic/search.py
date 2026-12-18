"""Enumerate graph grammar exactly, with ShinkaEvolve serving mutation parents.
No neural runtime, checkpoints, labels, numerical scenarios or parameter draws.
"""

import contextlib
import itertools
import json
import random
from pathlib import Path

import numpy as np
from shinka.database import DatabaseConfig, Program, ProgramDatabase

from grammar import Plan, certify


def add(p, parent=None, g=0):
    v = certify(p)
    if db.get(v["id"]):
        return
    # Only for parent diversity, not the final expression test.
    s = (
        100 * v["pass_floor"]
        + 5 * v["official_depth_lower"]
        + v["radius"]
        + v["load_visible"]
    )
    src = "from grammar import Plan\nfrom model import GNN\nplan=" + repr(p) + "\n"
    db.add(
        Program(
            id=v["id"],
            code=src,
            parent_id=parent.id if parent else None,
            generation=g,
            island_idx=0,
            combined_score=s,
            correct=v["pass_floor"],
            metadata=v,
            public_metrics={
                k: v[k]
                for k in ("count", "official_depth_lower", "radius", "load_visible")
            },
        )
    )
    archive.append(dict(**v, parent=parent.id if parent else None, generation=g))


def run(limit):
    for b in [("local",), ("diag",), ("full",)]:
        for f in ("none", "load", "load_material"):
            add(Plan(b, f))
    for generation in range(1, limit):
        with open("parent.log", "a") as log, contextlib.redirect_stdout(log):
            for _ in range(18):
                p, _, _ = db.sample(target_generation=generation)
                v = p.metadata
                b = tuple(v["blocks"])
                if len(b) >= limit:
                    continue
                for j in range(len(b) + 1):
                    for op in ["full", "local", "diag"]:
                        for f in ["load", "load_material", "none"]:
                            add(Plan(b[:j] + (op,) + b[j:], f), p, generation)
    # Exact closure to avoid missing a cheaper certificate by sampling.
    for k in range(1, limit + 1):
        for b in itertools.product(("full", "diag", "local"), repeat=k):
            for f in ("none", "load", "load_material"):
                add(Plan(b, f), None, limit)


if __name__ == "__main__":
    random.seed(811)
    np.random.seed(811)
    # Fresh archive per run. Preserve a previous archive if present.
    import tempfile

    archive = []
    with tempfile.TemporaryDirectory(dir=".") as tmp:
        path = Path(tmp) / "symbolic.sqlite"
        db = ProgramDatabase(
            DatabaseConfig(
                db_path=str(path),
                num_islands=1,
                archive_size=32,
                parent_selection_strategy="tournament",
                tournament_top_k=16,
                tournament_num_draws=3,
            ),
            embedding_model="",
        )
        run(4)
        db.close()
        path.replace("symbolic.sqlite")
    Path("certificates.json").write_text(json.dumps(archive, indent=1))
    keep = [
        v for v in archive if v["pass_floor"] and v["load_visible"] and v["radius"] >= 2
    ]
    print(
        len(archive),
        sum(v["parent"] is not None for v in archive),
        sum(v["pass_floor"] for v in archive),
        len(keep),
    )
    for k in range(1, 5):
        row = min(
            (v for v in keep if v["official_depth_lower"] >= k),
            key=lambda r: (r["count"], r["blocks"][0] != "full", r["blocks"]),
        )
        print(k, row["blocks"], row["feature"], row["count"])
