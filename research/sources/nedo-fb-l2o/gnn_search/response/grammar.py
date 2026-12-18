"""Exact symbolic grammar. No observations, parameters, random tensors or ML runtime."""

from fractions import Fraction as Q
from functools import cache
from itertools import product

AXES = {
    "coupling": ("factor", "direct", "duplicate"),
    "material": ("free", "anchor", "absent"),
    "exchange": ("tied", "pair"),
    "geometry": ("share", "both"),
    "feedback": ("absolute", "merged", "signed", "sum_signed", "node_signed"),
    "history": ("unsigned", "lateral"),
    "graph": ("row", "balanced"),
    "width": (96, 239, 240),
    "memory": (16, 32),
}


def family():
    for vals in product(*AXES.values()):
        yield dict(zip(AXES, vals))


def code(s):
    """Candidate DSL. The compiler of the certified subfamily is model.py."""
    A = {"factor": "alpha*A", "duplicate": "A+A2", "direct": "A"}[s["coupling"]]
    g = {"absent": "0", "anchor": "g[rho; omit midpoint]", "free": "g[rho]"}[
        s["material"]
    ]
    hist = {
        "absolute": "F*B+R*C",
        "merged": "(F+R)*B",
        "signed": "F*B+R*C+xs/max(S,R)*E",
        "sum_signed": "F*B+R*C+xs/(S+R)*E",
        "node_signed": "F*B+R*C+pair(dot(x,s)/max(norm(x),norm(s)))*E",
    }[s["feedback"]]
    return f"""onehop
geometry {s["geometry"]} knots {s["width"]}
filter (S*({A}+{g})+{hist})/(S+F+R)
exchange {s["exchange"]} via {s["graph"]}
history {s["history"]} knots {s["memory"]}
"""


def rank(matrix):
    a = [list(map(Q, row)) for row in matrix]
    r = 0
    for col in range(len(a[0])):
        row = next((k for k in range(r, len(a)) if a[k][col]), None)
        if row is None:
            continue
        a[r], a[row] = a[row], a[r]
        scale = a[r][col]
        a[r] = [x / scale for x in a[r]]
        for i in range(len(a)):
            if i != r and a[i][col]:
                a[i] = [x - a[i][col] * y for x, y in zip(a[i], a[r])]
        r += 1
    return r


@cache
def effects(material, feedback):
    # One edge knot and one exchange channel. All other spatial knots are
    # separated independently at the material anchor by the triangular read.
    # Exact symbolic linear forms on admissible observation families.
    mats = range(9)
    keys = ["A"]
    keys += [
        ("g", j)
        for j in mats
        if material == "free" or (material == "anchor" and j != 4)
    ]
    keys += [("B", j) for j in mats]
    if feedback != "merged":
        keys += [("C", j) for j in mats]
    if feedback in ("signed", "sum_signed", "node_signed"):
        keys += [("E", j) for j in mats]
    rows = []
    eta = {"signed": Q(1, 2), "sum_signed": Q(1, 4), "node_signed": Q(1)}.get(
        feedback, Q(0)
    )
    for j in mats:
        # S=1. Fresh, then warm h=x s=±x, then h=2x s=x.
        for f, r, sign in ((0, 0, 0), (0, 1, 1), (0, 1, -1), (1, 1, 1)):
            v = {
                "A": 1,
                ("g", j): 1,
                ("B", j): f + (r if feedback == "merged" else 0),
                ("C", j): r,
                ("E", j): sign * eta,
            }
            rows.append([Q(v.get(k, 0), 1) / (1 + f + r) for k in keys])
    return rank(rows), len(keys)


def assess(s):
    assert s.keys() == AXES.keys() and all(s[k] in vs for k, vs in AXES.items())
    bad = []
    # Exact null directions have priority over all other comparisons.
    if s["coupling"] == "factor":
        bad.append("product_gauge")
    if s["coupling"] == "duplicate":
        bad.append("additive_gauge")
    r, p = effects(s["material"], s["feedback"])
    if r < p:
        bad.append("material_gauge")
    if s["history"] == "unsigned":
        bad.append("two_identical_history_columns")
    if s["geometry"] == "share":
        bad.append("unread_spatial_columns")
    identified = not bad
    if s["graph"] == "row" and s["exchange"] == "pair":
        bad.append("negative_physical_pairing_star")
    if s["exchange"] == "tied":
        bad.append("no_neighbor_turn")
    if s["feedback"] not in ("signed", "sum_signed", "node_signed"):
        bad.append("parallel_history_blind")
    if s["feedback"] == "merged":
        bad.append("feedback_channels_tied")
    if s["material"] == "absent":
        bad.append("cold_material_blind")
    n, m = s["width"], s["memory"]
    modes = 2 if s["exchange"] == "pair" else 1
    cold = modes * (n**2 if s["geometry"] == "both" else n)
    if cold < 113574:
        bad.append("below_conservative_cold_certificate")
    # E-column difference at S=R, h=x, s=+x versus -x. Both variants
    # have identical features otherwise. Max normalizer has twice the
    # sensitivity and the same branch-independent upper bound |J|<=R.
    sign_gap = {"signed": "1/2", "sum_signed": "1/4", "node_signed": "1"}.get(
        s["feedback"], "0"
    )

    # For aligned s=x and end magnitudes (u,v), J/S is constant only for
    # node_signed. WLOG compare (1,1) and (1,2), with exact rational laws.
    def aligned(u, v):
        if s["feedback"] == "node_signed":
            return Q(u + v, u + v)
        if s["feedback"] in ("signed", "sum_signed"):
            return Q(
                u * u + v * v, (u + v) ** 2 * (1 + (s["feedback"] == "sum_signed"))
            )
        return Q(0)

    preserves = aligned(1, 1) == aligned(1, 2)
    certified = not bad and preserves
    return {
        "gauge_pass": identified,
        "failures": bad,
        "shape_rank": r,
        "shape_columns": p,
        "supported": not bad,
        "aligned_invariant": preserves,
        "signed_contrast": sign_gap,
        "selected_family": certified,
        "cold_dimensions": cold,
        "params": modes
        * (
            n * n * (1 + int(s["coupling"] == "duplicate"))
            + int(s["coupling"] == "factor")
            + p
            - 1
        )
        + 2 * m * m,
    }


def reference(s):
    return s["width"] == 240 and s["memory"] == 32 and assess(s)["selected_family"]
