"""Reviewer-driven symbolic edits with ShinkaEvolve parent sampling and full closure."""

import contextlib
import hashlib
import json
import random
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from shinka.database import DatabaseConfig, Program, ProgramDatabase

from grammar import AXES, assess, code, family, reference

items = {}


def add(s, stage, edit, par=None):
    src = code(s)
    uid = hashlib.sha256(src.encode()).hexdigest()[:20]
    if uid in items:
        assert items[uid]["spec"] == s
        return
    res = assess(s)
    row = dict(
        id=uid, spec=s, gen=stage, edit=edit, parent=par.id if par else None, **res
    )
    items[uid] = row
    # Tournament scores select parents only. Hard checks are evaluated again
    # after completion and cannot be offset with a weighted reward.
    db.add(
        Program(
            id=uid,
            code=src,
            generation=stage,
            island_idx=0,
            correct=res["gauge_pass"],
            combined_score=float(
                1 + bool(res["supported"]) + bool(res["selected_family"])
            ),
            parent_id=row["parent"],
            metadata={"spec": s, "edit": edit, "correct_means": "gauge_pass_only"},
            text_feedback=json.dumps(res["failures"]),
        )
    )


def draw(k):
    with open("parents.log", "a") as f, contextlib.redirect_stdout(f):
        return db.sample(target_generation=k)[0]


def run():
    seed = {
        "coupling": "direct",
        "material": "anchor",
        "exchange": "pair",
        "geometry": "both",
        "feedback": "absolute",
        "history": "lateral",
        "graph": "row",
        "width": 240,
        "memory": 32,
    }
    add(seed, 0, "unfactored plus and minus exchange")
    for name, vals in AXES.items():
        for v in vals:
            add(dict(seed, **{name: v}), 0, "single intervention " + name)
    for stage, fields, n, description in [
        (
            1,
            ("coupling", "material", "geometry"),
            10,
            "remove continuous compensation, anchor material",
        ),
        (
            2,
            ("history", "feedback", "exchange"),
            16,
            "separate signs including collinear motion",
        ),
        (3, ("graph", "feedback"), 20, "counterexample on unequal-degree graph"),
        (4, ("width", "memory"), 16, "check cold independent dimension"),
    ]:
        for _ in range(n):
            par = draw(stage)
            p = par.metadata["spec"]
            for field in fields:
                for value in AXES[field]:
                    add(dict(p, **{field: value}), stage, description, par)
            if stage == 3:
                add(
                    dict(
                        p,
                        feedback="node_signed",
                        graph="balanced",
                        exchange="pair",
                        history="lateral",
                        material="anchor",
                        coupling="direct",
                        geometry="both",
                    ),
                    stage,
                    "reviewer repair, aggregate after signed node normalization",
                    par,
                )
    for spec in family():
        add(spec, 5, "finite closure")
    rows = list(items.values())
    ref = next(row for row in rows if reference(row["spec"]))
    Path("archive.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)
    )
    Path("reference.json").write_text(json.dumps(ref, indent=2) + "\n")
    print(
        "DSL configurations",
        len(rows),
        "per stage",
        sorted(Counter(r["gen"] for r in rows).items()),
    )
    print("tournament descendants", sum(r["parent"] is not None for r in rows))
    for k in ("gauge_pass", "supported", "selected_family"):
        print(k, sum(r[k] for r in rows))
    print("non-exclusive exclusions", Counter(f for r in rows for f in r["failures"]))
    print("reference", ref)


if __name__ == "__main__":
    random.seed(45)
    np.random.seed(45)
    with tempfile.TemporaryDirectory(dir=".") as td:
        path = Path(td) / "responses.sqlite"
        db = ProgramDatabase(
            DatabaseConfig(
                db_path=str(path),
                num_islands=1,
                archive_size=64,
                parent_selection_strategy="tournament",
                tournament_top_k=32,
                tournament_num_draws=3,
            ),
            embedding_model="",
        )
        run()
        db.close()
        path.replace("responses.sqlite")
