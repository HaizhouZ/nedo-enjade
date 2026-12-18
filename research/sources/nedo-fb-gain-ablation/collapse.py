"""Remove the entire learned gain path and test the resulting fixed operator."""

from drift import build, obs, Graph
from training.nedo_fb.gain import symmetric
from watch import ROOT
from compare import emit
import numpy as np
import torch


@torch.inference_mode()
def check():
    records = []
    snap = list(obs())
    for model in ["base", "global", "both", "temporal"]:
        for path in sorted((ROOT / model / "run").glob("weights_*.pt")):
            k = int(path.stem[-6:])
            if k not in (1000, 6000, 50000, 100000, 200000, 300000, 400000, 500000):
                continue
            net = build(model, path)
            left, right = net.carrier.weight.chunk(2, 1)
            c0 = left.T @ left / 2
            c1 = (left.T @ right + right.T @ left) / 2
            c2 = right.T @ right / 2
            group = []
            for s in snap:
                f = s["gradient"] / net.force_unit_N
                graph = Graph(s)
                root = s["root"]
                mask = torch.zeros(1, f.size(1), 1, dtype=torch.bool)
                v, gain, z = net.vector(
                    f, s["history"], s["q"], graph, root, mask, diagnostics=True
                )
                a = symmetric(f, graph, root, mask)
                aa = symmetric(a, graph, root, mask)
                u = -(f @ c0 + a @ c1 + aa @ c2)
                error = float((u - v).norm() / v.norm())
                rec = dict(
                    model=model,
                    step=k,
                    seed=s["seed"],
                    family=s["family"],
                    outer=s["outer"],
                    fixed_error=error,
                    high_gain=float((gain > 0.99).float().mean()),
                    min_gain=float(gain.min()),
                    avg_gain=float(gain.mean()),
                    max_gain=float(gain.max()),
                )
                group.append(rec)
            values = np.array([r["fixed_error"] for r in group])
            print(
                model,
                k,
                "error p50/p90/max",
                *(f"{v:.4g}" for v in np.percentile(values, [50, 90, 100])),
                "D_min",
                f"{min(t['min_gain'] for t in group):.5g}",
                flush=True,
            )
            records.extend(group)
    emit(ROOT / "analysis/fixed_filter.csv", records)


if __name__ == "__main__":
    check()
