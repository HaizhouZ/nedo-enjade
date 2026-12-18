"""Audit identifiability and the signed radial derivative with existing CPU files."""

import csv, json
from pathlib import Path
import numpy as np
import torch
from drift import build, obs, Graph
from training.nedo_fb.gain import graph_inputs, graph_transpose
from compare import emit
from watch import ROOT

OUT = ROOT / "analysis/cg"
OUT.mkdir(exist_ok=True, parents=True)


def cg():
    torch.manual_seed(50)
    v = torch.randn(9, 9, dtype=torch.float64)
    A = v.T @ v + torch.eye(9, dtype=v.dtype)
    b = torch.randn(9, dtype=v.dtype)
    x = torch.zeros_like(b)
    r = b.clone()
    p = r.clone()
    old = []
    results = []
    E = lambda x: 0.5 * x @ (A @ x) - b @ x
    for k in range(6):
        a = (r @ r) / (p @ (A @ p))
        if k:
            P = torch.stack([r, last], 1)
            H = P.T @ A @ P
            coef = torch.linalg.solve(H, P.T @ r)
            reference = torch.stack([a, a * beta])
            torch.testing.assert_close(coef, reference, rtol=1e-9, atol=1e-13)
            T = torch.tensor([[1.0, 0.0], [beta, a]], dtype=A.dtype)
            assert torch.linalg.eigvalsh(T.T @ H @ T).min() > 0
        last = p
        old.append(r)
        y = x + a * p
        span = torch.stack(old, 1)
        xp = span @ torch.linalg.solve(span.T @ A @ span, span.T @ b)
        torch.testing.assert_close(y, xp, atol=1e-11, rtol=1e-10)
        results.append(
            dict(
                iter=k + 1,
                diff=float((y - xp).norm()),
                energy=float(E(y)),
                scaled_direction_diff=float((y - (x + (a / 10) * (10 * p))).norm()),
                two_dimensional_Hessian_min=float(
                    torch.linalg.eigvalsh(T.T @ H @ T).min()
                )
                if k
                else None,
            )
        )
        x = y
        r1 = r - a * (A @ p)
        beta = (r1 @ r1) / (r @ r)
        r = r1
        p = r + beta * p
    return results


def radial():
    # train.py logs only finite valid samples. Consult the per-window counts.
    a = np.fromfile("base/run/trial.bin", np.float32).reshape(-1, 6).astype(float)
    logs = [
        json.loads(t)
        for t in open("base/run/train.jsonl")
        if json.loads(t)["step"] <= 6000
    ]
    groups = {}
    pos = 0
    last = 0
    for r in logs:
        n = round((r["step"] - last) * 8 * r["accepted_fraction"])
        last = r["step"]
        window = a[pos : pos + n]
        pos += n
        groups.setdefault(r["source"], []).append(window)
        groups.setdefault("all", []).append(window)
        assert np.isclose(
            np.median(window[:, 0]), r["median_slope_J"], rtol=1e-5, atol=1e-28
        )
    out = []
    for source, entries in groups.items():
        data = np.concatenate(entries)
        s = data[:, 0]
        q = data[:, 2]
        curve = 2 * (q - s)
        good = (s < 0) & (curve > 0)
        ratio = curve[good] / (-s[good])
        out.append(
            dict(
                source=source,
                count=len(s),
                valid_curvature=int(good.sum()),
                p10=float(np.percentile(ratio, 10)),
                p50=float(np.median(ratio)),
                p90=float(np.percentile(ratio, 90)),
                below_half=float(np.mean(ratio < 0.5)),
                above_2=float(np.mean(ratio > 2)),
                above_1=float(np.mean(ratio > 1)),
            )
        )
    return out


@torch.inference_mode()
def counterfactual():
    ref, final = [build("base", f"base/run/weights_{k:06d}.pt") for k in (6000, 50000)]
    results = []
    for sample in obs():
        f = sample["gradient"] / ref.force_unit_N
        h = sample["history"]
        root = sample["root"]
        graph = Graph(sample)
        q = sample["q"]
        fixed = torch.zeros(1, f.size(1), 1, dtype=torch.bool)
        u, gate, z = ref.vector(f, h, q, graph, root, fixed, diagnostics=True)
        v, final_gate, z2 = final.vector(f, h, q, graph, root, fixed, diagnostics=True)
        w = final.carrier.weight
        drive, _ = graph_inputs(f, h, q, graph, root, fixed)

        def calc(w, gate):
            return -graph_transpose((((drive @ w.T) * gate) @ w), graph, root, fixed)

        # Per-state effective gain is linear in 96 coefficients. Restricted to symmetric 6x6 matrices.
        triangles = torch.triu_indices(6, 6)
        basis = w.double()[:, triangles[0]] * w.double()[:, triangles[1]]
        rank = int(torch.linalg.matrix_rank(basis))
        results.append(
            dict(
                seed=sample["seed"],
                family=sample["family"],
                outer=sample["outer"],
                paired_step_ratio=float(v.norm() / u.norm()),
                vector_change=float((v - u).norm() / u.norm()),
                freeze_W=float(calc(ref.carrier.weight, final_gate).norm() / u.norm()),
                freeze_D=float(calc(w, gate).norm() / u.norm()),
                rank=rank,
                gain_flat_error=float(
                    (v - calc(w, final_gate.mean(1, keepdim=True))).norm() / v.norm()
                ),
            )
        )
    return results


if __name__ == "__main__":
    out = cg()
    (OUT / "cg.json").write_text(json.dumps(out, indent=2))
    print("CG vs projected", max(x["diff"] for x in out))
    stats = radial()
    print(stats[1])
    emit(OUT / "radial.csv", stats)
    results = counterfactual()
    emit(OUT / "paired.csv", results)
    first = [r for r in results if r["outer"] == 1]
    print(
        "median ratio",
        len(first),
        {k: np.median([r[k] for r in first]).item() for k in list(results[0])[3:]},
    )
