"""Finite grammar for one-hop neural operators. Only symbolic decisions.
No ML runtime, tensors, physical frames, sampled weights, or validation scores.
"""

from itertools import product
from math import ceil

CEILING = 113574
AXES = {
    "activation": ("relu", "leaky", "sigmoid", "silu"),
    "radius": ("edge", "receiver", "erase"),
    "decoder": ("factored", "direct"),
    "routing": ("premean", "edge", "receiver"),
    "state": ("current", "full"),
    "skip": ("shared_bias", "separate_z"),
}


def family():
    for a in product(*AXES.values()):
        yield dict(zip(AXES, a))


def program(spec):
    act = spec["activation"]
    # Local lengths and inner products are invariant layers. z is held
    # out of the encoder to make the identifiability argument possible.
    h = {
        "premean": f"h={act}(W*mean(phi)+b); v={act}(D*h+B*mean(phi)+beta*mean(z)+d)",
        "edge": f"h={act}(W*phi+b); v={act}(D*h+B*phi+beta*z+d)",
        "receiver": f"h=mean({act}(W*phi+b)); v={act}(D*h+B*phi+beta*z+d)",
    }[spec["routing"]]
    if spec["skip"] == "shared_bias":
        h = h.replace("D*h+", "D*h+c+")
    vec = "V*Z" if spec["decoder"] == "direct" else "diag(w)*V*Z"
    # In edge normalization, decode each message in its own current
    # magnitude. In premean all channels are reduced before nonlinearity.
    return f"""exchange=one; state={spec["state"]}; normalize_restore={spec["radius"]}
{h}
direction=aggregate(sum_channel(v*({vec})))"""


def screen(s):
    assert set(s) == set(AXES) and all(v in AXES[k] for k, v in s.items())
    gauges = []
    if s["activation"] in ("relu", "leaky"):
        gauges.append("hidden_row_times_c__next_column_div_c")
    if s["decoder"] == "factored":
        gauges.append("vector_lift_times_c__decoder_div_c")
    if s["skip"] == "shared_bias":
        gauges.append("two_bias_offsets_cancel")
    failures = gauges.copy()
    if s["state"] == "current":
        failures.append("no_history_observation")
    if s["radius"] == "erase":
        failures.append("cold_scale_invisible")
    if s["radius"] == "edge" and s["routing"] != "receiver":
        failures.append("collinear_edge_collapse")
    if s["radius"] == "edge" and s["routing"] == "receiver":
        failures.append("pooled_hidden_constant_on_collinear_edge")
    if s["routing"] == "premean":
        # At center e1, neighbor +e1,-e1 vs +e2,-e2: equal pooled
        # vectors, pooled intranode Gram and average cross dot product.
        failures.append("direction_contrast_erased")
    # These are separate design preferences among eligible structures.
    # A sigmoid alternative has an identifiable analytic parameterization
    # too. Its large positive preactivation derivative tends to zero.
    costs = []
    if s["activation"] == "sigmoid":
        costs.append("saturating_positive_tail")
    if s["routing"] == "edge":
        costs.append("dense_matrix_per_edge")
    return {
        "gauge_screen": not gauges,
        "feasible": not failures,
        "failures": failures,
        "preferences_lost": costs,
        "retained": not failures and not costs,
    }


def widths():
    # With channel counts aligned to 8, every width has a unique smallest
    # eligible partner. All larger partners are dominated. A 384 x 296
    # feasible pair also bounds the search for a lower per-edge cost.
    # For any nonempty graph (isolates have a self edge) E_dir >= N.
    for h in range(8, 1025, 8):
        v = 8 * ceil(CEILING / (8 * h))
        yield {
            "hidden": h,
            "channels": v,
            "cold_floor": h * v,
            "params": 19 * h + h * v + 26 * v,
            "node_macs": h * v,
            "edge_macs": 18 * h + 25 * v,
        }


def select_width():
    opts = list(widths())
    win = min(opts, key=lambda s: s["node_macs"] + s["edge_macs"])
    q = win["edge_macs"]
    assert 18 * 1024 > q
    assert all(q <= x["edge_macs"] for x in opts)
    return win
