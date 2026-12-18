"""Agent proposals, ShinkaEvolve sampled parents and exhaustive closure.
Run with ../.venv/bin/python search.py from this folder.
"""

import contextlib
import hashlib
import json
import random
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from shinka.database import DatabaseConfig, Program, ProgramDatabase

from grammar import AXES, family, program, screen, select_width, widths

rows = {}


def add(s, stage, edit, p=None):
    src = program(s)
    uid = hashlib.sha256(src.encode()).hexdigest()[:18]
    if uid in rows:
        assert rows[uid]["spec"] == s
        return
    res = screen(s)
    item = {
        "id": uid,
        "spec": s,
        "parent": p.id if p else None,
        "stage": stage,
        "edit": edit,
        **res,
    }
    rows[uid] = item
    db.add(
        Program(
            id=uid,
            code=src,
            generation=stage,
            island_idx=0,
            parent_id=item["parent"],
            metadata={
                "spec": s,
                "meaning_of_correct": "passes_exact_gauge_screen_only",
                "edit": edit,
            },
            text_feedback=json.dumps(res["failures"] + res["preferences_lost"]),
            correct=res["gauge_screen"],
            combined_score=1 + int(res["feasible"]) + int(res["retained"]),
        )
    )


def run():
    s = {
        "activation": "leaky",
        "radius": "receiver",
        "decoder": "direct",
        "routing": "edge",
        "state": "full",
        "skip": "separate_z",
    }
    add(s, 0, "homogeneous hidden controls")
    add(dict(s, activation="sigmoid"), 0, "reviewer analytic activation")
    add(
        dict(s, activation="silu", radius="edge"),
        0,
        "analytic with nonflat positive tail",
    )
    add(dict(s, activation="silu", routing="premean"), 0, "aggregation control")
    add(dict(s, activation="relu", decoder="factored"), 0, "layer rescaling control")
    with open("parents.log", "w") as log, contextlib.redirect_stdout(log):
        for stage, keys in enumerate(
            [
                ("activation", "decoder", "skip"),
                ("radius", "state", "routing"),
                ("routing", "activation", "radius"),
            ],
            1,
        ):
            for _ in range(16):
                p, *_ = db.sample(target_generation=stage)
                for axis in keys:
                    for val in AXES[axis]:
                        add(
                            dict(p.metadata["spec"], **{axis: val}),
                            stage,
                            "mutate " + axis,
                            p,
                        )
    for item in family():
        add(item, 4, "complete grammar")
    data = list(rows.values())
    (best,) = [v for v in data if v["retained"]]
    result = {**best, **select_width()}
    Path("archive.jsonl").write_text(
        "".join(json.dumps(v, sort_keys=True) + "\n" for v in data)
    )
    Path("winner.json").write_text(json.dumps(result, indent=2) + "\n")
    Path("widths.json").write_text(json.dumps(list(widths()), indent=1) + "\n")
    for key in ("stage", "gauge_screen", "feasible", "retained"):
        print(key, Counter(v[key] for v in data))
    print(
        "total", len(data), "tournament children", sum(bool(v["parent"]) for v in data)
    )
    print("retained", result)


if __name__ == "__main__":
    random.seed(45)
    np.random.seed(45)
    with tempfile.TemporaryDirectory(dir=".") as td:
        path = Path(td) / "neural.sqlite"
        db = ProgramDatabase(
            DatabaseConfig(
                db_path=str(path),
                num_islands=1,
                archive_size=48,
                parent_selection_strategy="tournament",
                tournament_top_k=16,
                tournament_num_draws=3,
            ),
            embedding_model="",
        )
        run()
        db.close()
        path.replace("neural.sqlite")
