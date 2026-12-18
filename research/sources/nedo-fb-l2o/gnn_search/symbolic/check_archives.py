"""Verify symbolic substitutions and emit Lean goals. No ML imports or sampled tensors."""

import ast
import itertools
import json
from pathlib import Path

from grammar import Plan, certify


def formal():
    src = json.loads(Path("certificates.json").read_text())
    expected = {
        Plan(b, f).key()
        for k in range(1, 5)
        for b in itertools.product(("full", "diag", "local"), repeat=k)
        for f in ("none", "load", "load_material")
    }
    assert expected == {r["id"] for r in src} and len(expected) == len(src)

    def ops(blocks):
        return (
            "["
            + ", ".join(".localMLP" if b == "local" else "." + b for b in blocks)
            + "]"
        )

    keep = []
    lines = ["import Containment", "open Capacity", "namespace Archive", ""]
    for record in src:
        plan = Plan(tuple(record["blocks"]), record["feature"])
        t = certify(plan)
        assert json.loads(json.dumps(t)) == {k: record[k] for k in t}
        arch = ops(plan.blocks)
        depth = t["official_depth_lower"]
        lines.append("example : count " + arch + " = " + str(depth) + " := by decide")
        if t["pass_floor"]:
            lines.append("example {B H : Type} (layer : B → H → H) (p : B) (h : H) :")
            lines.append(f"    run layer (bind {arch} [p]) h = layer p h := by")
            lines.append(f"  exact preserve layer {arch} [p] (by change 1 ≤ count {arch}; decide) h")
            if t["load_visible"] and t["radius"] >= 2:
                keep.append(t)
    lines.append("end Archive")
    Path("Archive.lean").write_text("\n".join(lines) + "\n")
    assert len(keep) == 160
    assert min(v["count"] for v in keep) == 113958
    assert min(v["count"] for v in keep if v["official_depth_lower"] >= 2) == 197766
    print(
        len(src),
        "certificates,",
        sum(v["pass_floor"] for v in src),
        "embeddings,",
        len(keep),
        "with both extra capabilities",
    )


def upstream():
    # Static regression guard for width, normalization placement, residuals and pooling.
    path = Path.home() / "Documents/nedo-official/nedo/nn/network.py"
    tree = ast.parse(path.read_text())
    modules = {a.name: a for a in tree.body if isinstance(a, ast.ClassDef)}

    def method(cls, fn):
        return ast.unparse(
            next(
                a
                for a in modules[cls].body
                if isinstance(a, ast.FunctionDef) and a.name == fn
            )
        )

    init = method("LearnedOptimizer", "__init__")
    assert "width: int=96" in init and "depth: int=1" in init
    assert "nn.Linear(9, width)" in init and "nn.LayerNorm(width)" in init
    assert "self.scale_controller(hidden.mean(dim=1, keepdim=True))" in method(
        "LearnedOptimizer", "forward"
    )
    forward = method("MeanGraphBlock", "forward")
    for s in (
        "graph.neighbor_mean(self.norm1(x))",
        "x = x + self.projection(mean)",
        "return x + self.mlp(self.norm2(x))",
    ):
        assert s in forward
    assert Plan(("full",), "none").parameters == 113574
    print("Checked the local baseline source by AST.")


if __name__ == "__main__":
    upstream()
    formal()
