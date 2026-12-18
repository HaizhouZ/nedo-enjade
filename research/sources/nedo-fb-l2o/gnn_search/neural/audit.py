"""Check archived formulas and code without loading torch or evaluating a policy."""

import ast
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

from grammar import CEILING, family, program, screen, select_width, widths

# Only import the AST-based counter; the previous experiment has no role in ranking.
sys.path.insert(0, str(Path("../joint").resolve()))
spec = importlib.util.spec_from_file_location("baseline_ast", "../joint/audit.py")
counts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(counts)
counts.official_ceiling()

items = [json.loads(line) for line in Path("archive.jsonl").read_text().splitlines()]
assert len(items) == 288
seen = set()
for item in items:
    cfg = item["spec"]
    assert item["id"] not in seen
    assert item["id"] == hashlib.sha256(program(cfg).encode()).hexdigest()[:18]
    assert not item["parent"] or item["parent"] in seen
    assert all(item[k] == v for k, v in screen(cfg).items())
    seen.add(item["id"])
assert {program(c) for c in family()} == {program(r["spec"]) for r in items}
short = [it for it in items if it["feasible"]]
assert len(short) == 4
(best,) = [it for it in short if it["retained"]]
assert best["spec"] == {
    "activation": "silu",
    "radius": "receiver",
    "routing": "receiver",
    "decoder": "direct",
    "state": "full",
    "skip": "separate_z",
}
win = json.loads(Path("winner.json").read_text())
assert win == {**best, **select_width()}
widths0 = json.loads(Path("widths.json").read_text())
assert widths0 == list(widths())
for w in widths0:
    m, n = w["hidden"], w["channels"]
    assert m * (n - 8) < CEILING <= m * n
    assert w["edge_macs"] >= win["edge_macs"]
    assert w["edge_macs"] + w["node_macs"] >= win["edge_macs"] + win["node_macs"]
assert (
    18 * 1024 > win["edge_macs"]
    and 18 * 1024 + CEILING > win["edge_macs"] + win["node_macs"]
)

src = Path("model.py").read_text()
tree = ast.parse(src)
net = next(
    v for v in tree.body if isinstance(v, ast.ClassDef) and v.name == "NeuralUpdate"
)
fn = {f.name: f for f in net.body if isinstance(f, ast.FunctionDef)}
init = fn["__init__"]
m, n = [ast.literal_eval(a) for a in init.args.defaults[:2]]
assert (m, n) == (win["hidden"], win["channels"])
sizes = {"hidden": m, "channels": n}


def size(t):
    return sizes[t.id] if isinstance(t, ast.Name) else ast.literal_eval(t)


weights = {}
for v in init.body:
    if (
        isinstance(v, ast.Assign)
        and isinstance(v.value, ast.Call)
        and ast.unparse(v.value.func) == "nn.Linear"
    ):
        a, b = map(size, v.value.args)
        bias = next(
            (ast.literal_eval(q.value) for q in v.value.keywords if q.arg == "bias"),
            True,
        )
        weights[v.targets[0].attr] = (a, b, bias)
assert weights == {
    "encode": (18, m, True),
    "mix": (m, n, False),
    "edge": (19, n, True),
    "vector": (6, n, False),
}
assert sum((a + int(bias)) * b for a, b, bias in weights.values()) == win["params"]
fwd = ast.unparse(fn["forward"])
reads = [
    node
    for node in ast.walk(fn["forward"])
    if isinstance(node, ast.Call)
    and isinstance(node.func, ast.Attribute)
    and node.func.attr == "index_select"
]
assert [ast.unparse(x) for x in reads if ast.unparse(x.args[1]) == "src"] == [
    "packet.index_select(1, src)"
]
assert fwd.count("F.silu(") == 2 and fwd.count("self.mix(hidden)") == 1
assert "self.vector.weight.T" in fwd and "pool(messages)" in fwd
assert "current * pool(messages)" in fwd
assert not any(
    t in src
    for t in [
        "torch.load",
        "torch.linalg.solve",
        "spline",
        "cholesky",
        "inverse(",
        ".backward(",
        "optim.",
        "nn.LayerNorm",
        "step_head",
        "scale_head",
    ]
)
assert not any(isinstance(t, (ast.For, ast.While)) for t in ast.walk(fn["forward"]))
soc = ast.parse(Path("../../training/nedo_fb/soc.py").read_text())
f = {v.name: ast.unparse(v) for v in ast.walk(soc) if isinstance(v, ast.FunctionDef)}
assert "return ((d * (0.5 * ad - b)).sum(), ad - b)" in f["natural_increment"]
assert (
    "g = linear + gather(" in f["score"]
    and "return (q + a + b, g, q, a, b, r)" in f["score"]
)
checks = [
    s.split("|")[1].strip()
    for s in Path("CHECKS.md").read_text().splitlines()
    if s.startswith("| ")
][1:]
assert checks == [v[0] for v in counts.RULES] and len(set(checks)) == 39
print("Archive, AST, 39 independent entries and integer cost comparisons passed.")
print(
    "Candidate",
    win["id"],
    "parameters",
    win["params"],
    "cross-block differential dimension",
    m * n,
)
