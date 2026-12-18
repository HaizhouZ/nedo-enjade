"""One-hop only. Genetic changes operate on graph formulas, never weights or data.
The archive stores scores for directing the next mutation, not evidence of correctness.
"""

import contextlib
import hashlib
import itertools
import json
import random
import tempfile
from pathlib import Path

import numpy as np
from shinka.database import DatabaseConfig, Program, ProgramDatabase

from contract import RULES, check, default_plan

root = Path(__file__).resolve().parent
archive = {}
grids = (96, 160, 224, 239, 240, 256)
memories = (32, 96, 240)


def valid(c):
    return c["hops"] == 1 and (c["history"] == "local" or c["reduction"] == "edge")


def put(c, phase, parent=None, edit="seed"):
    if not valid(c):
        return
    txt = (
        "from model import Design, GraphUpdate\nplan=Design(**"
        + repr(dict(sorted(c.items())))
        + ")\n"
    )
    uid = hashlib.sha256(txt.encode()).hexdigest()[:20]
    if uid in archive:
        return
    result = check(c)
    archive[uid] = {
        "id": uid,
        "spec": c,
        "generation": phase,
        "parent": parent.id if parent else None,
        "edit": edit,
        **result,
    }
    # No summed weights: tournament only chooses where to try the next substitution.
    # Every counterexample is kept; 'correct' is always false for a failed joint gate.
    good = result["structural_subset"]
    score = int(good) * 100 - len(result["violated"]) - result["params"] / 1e6
    db.add(
        Program(
            id=uid,
            code=txt,
            parent_id=parent.id if parent else None,
            generation=phase,
            island_idx=0,
            correct=good,
            combined_score=score,
            metadata={
                "spec": c,
                "edit": edit,
                "correct_means": "structural_subset_only",
                "joint_pass": result["all_pass"],
            },
            public_metrics={
                "spatial_dim_bound": result["cold"],
                "parameters": result["params"],
            },
            text_feedback=json.dumps({k: result[k] for k in ("violated", "unproven")}),
        )
    )


def parent(phase):
    with open("tournament.log", "a") as log, contextlib.redirect_stdout(log):
        p, _, _ = db.sample(target_generation=phase)
    return p


def run():
    # The first edge kernels are the two agents' one-hop proposals, and controls.
    for n in (96, 240, 256):
        for axis in ("length", "joint"):
            for reduction in ("vertex", "edge"):
                put(
                    dict(
                        default_plan(),
                        spatial=n,
                        temporal=96,
                        reduction=reduction,
                        axes=axis,
                    ),
                    0,
                )
    for _ in range(12):
        p = parent(1)
        for h, k, s in itertools.product(
            ("sender", "local", "both"), ("length", "angle", "joint"), (True, False)
        ):
            # Reviewer proposed nonlinear edge evaluation before neighbor cancellation.
            put(
                dict(p.metadata["spec"], reduction="edge", history=h, axes=k, signed=s),
                1,
                p,
                "compare history placement, source/receiver invariants and signed channels",
            )
    for _ in range(24):
        p = parent(2)
        for n, m, l in itertools.product(grids, memories, (64, 128)):
            put(
                dict(p.metadata["spec"], spatial=n, temporal=m, denominator=l),
                2,
                p,
                "vary independent spatial and temporal channel counts with proven slope envelope",
            )
    # The reviewer's zero-mean triangle shows forced ascent regardless of the
    # weights of a base witness. Mutate the convex coefficient domain only.
    for _ in range(18):
        p = parent(3)
        put(
            dict(p.metadata["spec"], domain="wide"),
            3,
            p,
            "permit smaller direct responses while preserving relative slope bounds",
        )
    # Complete the finite grammar so tournament selection cannot remove a certificate.
    for mode, n, m, l, h, r, k, s in itertools.product(
        ("base", "wide"),
        grids,
        memories,
        (64, 128),
        ("local", "sender", "both"),
        ("edge", "vertex"),
        ("length", "angle", "joint"),
        (False, True),
    ):
        put(
            dict(
                default_plan(),
                spatial=n,
                temporal=m,
                domain=mode,
                denominator=l,
                history=h,
                reduction=r,
                axes=k,
                signed=s,
            ),
            4,
            None,
            "closure",
        )
    assert len(archive) == 1728
    rows = list(archive.values())
    assert all(len(x["status"]) == len(RULES) and x["spec"]["hops"] == 1 for x in rows)
    print(
        "joint rules",
        len(RULES),
        "total",
        len(rows),
        "Shinka children",
        sum(r["parent"] is not None for r in rows),
    )
    print("per stage", [sum(v["generation"] == i for v in rows) for i in range(5)])
    print(
        "subset",
        sum(v["structural_subset"] for v in rows),
        "complete",
        sum(v["all_pass"] for v in rows),
    )
    Path("archive.jsonl").write_text(
        "".join(json.dumps(v, sort_keys=True) + "\n" for v in rows)
    )
    # Reference for review, not a claim of winning. Round up the minimum size (239) to 240 meeting the
    # differential threshold; likewise keep temporal capacity at least that large.
    v = next(
        x
        for x in rows
        if x["spec"] == dict(default_plan(), spatial=240, temporal=240, domain="wide")
    )
    Path("reference.json").write_text(json.dumps(v, indent=2))
    print("reference", v["id"], v["spec"], "parameters", v["params"])
    labels = {
        "S": "源码检查",
        "P": "数学推导",
        "F": "不满足",
        "C": "有条件",
        "U": "未证",
    }
    lines = [
        "# 单跳参考结构的联合验收清单",
        "",
        "以下 39 项是从历史要求和材料拆分的检查项。代码检查、含 Lean 引理的推导、待验证前提和实际反例分别记录。所有条目均保留，无加权抵消。",
        "",
        "| 编号 | 性质 | 独立检查内容 | 状态 | 依据 |",
        "|---|---|---|---|---|",
    ]
    for uid, label, desc, evidence, _ in RULES:
        lines.append(
            f"| {uid} | {label} | {desc} | {labels[v['status'][uid]]} | {evidence} |"
        )
    for key, label in labels.items():
        print(label, sum(val == key for val in v["status"].values()))
    Path("CHECKLIST.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    random.seed(45)
    np.random.seed(45)
    with tempfile.TemporaryDirectory(dir=".") as td:
        path = Path(td) / "joint.sqlite"
        db = ProgramDatabase(
            DatabaseConfig(
                db_path=str(path),
                num_islands=1,
                archive_size=64,
                parent_selection_strategy="tournament",
                tournament_top_k=24,
                tournament_num_draws=3,
            ),
            embedding_model="",
        )
        run()
        db.close()
        path.replace("joint.sqlite")
