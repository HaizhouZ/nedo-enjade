"""Static audit of source, symbolic records and arithmetic of witness sizes.
Uses no torch import, model initialization, optimizer, data or probes.
"""

import ast
import hashlib
import itertools
import json
from pathlib import Path

from contract import RULES, check, default_plan


def plan(mode, n, m, d, r, s, h, u):
    return dict(
        default_plan(),
        domain=mode,
        spatial=n,
        temporal=m,
        denominator=d,
        reduction=r,
        axes=s,
        history=h,
        signed=u,
    )


def official_ceiling():
    """Count the actual LayerNorm and Linear parameters of the local baseline.
    Read the AST only. Do not instantiate the official module.
    """
    network = Path.home() / "Documents/nedo-official/nedo/nn/network.py"
    classes = {
        n.name: n
        for n in ast.parse(network.read_text()).body
        if isinstance(n, ast.ClassDef)
    }
    init = {
        k: next(
            f
            for f in classes[k].body
            if isinstance(f, ast.FunctionDef) and f.name == "__init__"
        )
        for k in ("LearnedOptimizer", "MeanGraphBlock")
    }
    args = init["LearnedOptimizer"].args
    defs = {
        a.arg: ast.literal_eval(v)
        for a, v in zip(args.args[-len(args.defaults) :], args.defaults)
    }
    depth = defs["depth"]
    assert depth == 1 and defs["width"] == 96

    def width(expr):
        if isinstance(expr, ast.Constant):
            return expr.value
        if isinstance(expr, ast.Name):
            assert expr.id == "width"
            return defs["width"]
        assert isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Mult)
        return width(expr.left) * width(expr.right)

    def count(cls):
        total = 0
        for call in ast.walk(init[cls]):
            if not isinstance(call, ast.Call):
                continue
            name = ast.unparse(call.func)
            if name in {"nn.Linear", "nn.LayerNorm"}:
                assert not call.keywords
                a = width(call.args[0])
                total += (
                    2 * a if name == "nn.LayerNorm" else (a + 1) * width(call.args[1])
                )
            elif name.startswith("nn.") and not name.startswith("nn.init."):
                assert name in {
                    "nn.Sequential",
                    "nn.ModuleList",
                    "nn.GELU",
                    "nn.SiLU",
                }, name
        return total

    assert "MeanGraphBlock(width) for _ in range(depth)" in ast.unparse(
        init["LearnedOptimizer"]
    )
    ceiling = count("LearnedOptimizer") + depth * count("MeanGraphBlock")
    assert ceiling == 113574
    print("Official AST, parameter upper bound on differential rank", ceiling)


def verify():
    official_ceiling()
    phys = ast.parse(Path("../../training/nedo_fb/soc.py").read_text())
    f = {
        a.name: ast.unparse(a) for a in ast.walk(phys) if isinstance(a, ast.FunctionDef)
    }
    assert "return ((d * (0.5 * ad - b)).sum(), ad - b)" in f["natural_increment"]
    assert (
        "natural_increment(full[i, :n], ad, world.rhs[i][:n])"
        in f["training_quadratic"]
    )
    assert (
        "g = linear + gather(" in f["score"]
        and "return (q + a + b, g, q, a, b, r)" in f["score"]
    )
    source = Path("model.py").read_text()
    tree = ast.parse(source)
    nodes = [v for v in ast.walk(tree) if isinstance(v, ast.FunctionDef)]
    forward = next(v for v in nodes if v.name == "forward")
    calls = {ast.unparse(v.func) for v in ast.walk(forward) if isinstance(v, ast.Call)}
    assert all(
        no not in source
        for no in [
            "P(P(",
            "neighbor_mean",
            "torch.linalg.solve",
            "torch.inverse",
            "rollout(",
            ".backward(",
            ".cuda(",
            "optim.",
        ]
    )
    assert all(x not in calls for x in ("torch.mm", "torch.bmm", "torch.matmul"))
    assert all(not isinstance(v, (ast.For, ast.While)) for v in ast.walk(forward))
    assert source.count(".index_add(") == 1
    # One mean per branch, with no message of a previous message as an input.
    assert source.count("mean(msg)") == 2 and source.count("mean(x.index_select") == 1
    assert len(RULES) == len({v[0] for v in RULES}) == 39
    assert "Load.conflict" not in Path("CHECKLIST.md").read_text()
    scopes = [
        l.strip("|").split("|")
        for l in Path("SCOPE.md").read_text().splitlines()
        if l.startswith("| ")
    ][1:]
    assert [r[0].strip() for r in scopes] == [r[0] for r in RULES]
    refs = [
        "import Locality",
        "-- Theorem references and dependencies only, not a certificate of deployment.",
    ]
    for uid, quantifier, example, terms in scopes:
        assert quantifier.strip() and example.strip() and terms.strip()
        refs.append("-- " + uid.strip())
        refs.extend("#print axioms " + name for name in terms.split())
    Path("Scope.lean").write_text("\n".join(refs) + "\n")
    assert default_plan()["hops"] == 1
    rows = [json.loads(l) for l in Path("archive.jsonl").read_text().splitlines()]
    expected = {
        tuple(sorted(plan(mode, n, m, d, r, s, h, u).items()))
        for mode, n, m, d, r, s, h, u in itertools.product(
            ("base", "wide"),
            (96, 160, 224, 239, 240, 256),
            (32, 96, 240),
            (64, 128),
            ("edge", "vertex"),
            ("length", "angle", "joint"),
            ("local", "sender", "both"),
            (False, True),
        )
        if r == "edge" or h == "local"
    }
    assert (
        len(rows) == len(expected)
        and {tuple(sorted(r["spec"].items())) for r in rows} == expected
    )
    known = set()
    emit = [
        "import Amplitude",
        "namespace Candidates",
        "-- Per-program integer checks. Not a verification of Python.",
    ]
    for row in rows:
        assert not row["parent"] or row["parent"] in known
        assert row["id"] not in known
        known.add(row["id"])
        c = row["spec"]
        n = c["spatial"]
        m = c["temporal"]
        src = (
            "from model import Design, GraphUpdate\nplan=Design(**"
            + repr(dict(sorted(c.items())))
            + ")\n"
        )
        assert row["id"] == hashlib.sha256(src.encode()).hexdigest()[:20]
        assert all(row[k] == v for k, v in check(c).items())
        assert set(row["status"]) == {v[0] for v in RULES}
        if row["structural_subset"]:
            assert c["axes"] == "joint" and c["reduction"] == "edge" and c["signed"]
            emit.append(
                f"theorem id_{row['id']} : (113574:Nat) ≤ 2*{n}^2 ∧ 64 ≤ {c['denominator']} ∧ {row['params']} = 2*{n}^2+2*{m}^2+1 := by decide"
            )
        if not c["signed"]:
            assert row["status"]["I01"] == "F"
        if c["reduction"] == "vertex":
            assert row["status"]["X02"] == "F"
        if 2 * n * n < 113574:
            assert row["status"]["X01"] == "F"
        assert not row["all_pass"]
    ref = json.loads(Path("reference.json").read_text())
    assert ref in rows and ref["structural_subset"] and not ref["violated"]
    assert ref["gain_lower"] == "19/128" and ref["gain_upper"] == "53/32"
    assert ref["params"] == 230401 and ref["cold"] == 115200
    assert sum(r["structural_subset"] for r in rows) == 108
    for mode, q4 in [("base", "forced_ascent"), ("wide", "represents_optimum")]:
        subgroup = [
            r for r in rows if r["spec"]["domain"] == mode and r["structural_subset"]
        ]
        assert len(subgroup) == 54
        assert all(
            r["triangle_Q4"] == q4 and r["triangle_Q9"] == "forced_ascent"
            for r in subgroup
        )
    assert any(r["generation"] == 3 and r["parent"] for r in rows)
    Path("Candidates.lean").write_text("\n".join(emit + ["end Candidates", ""]))
    print(
        "39 checks, 1728 one-hop specs, 108 structural witnesses, 0 claims of full completion"
    )


if __name__ == "__main__":
    verify()
