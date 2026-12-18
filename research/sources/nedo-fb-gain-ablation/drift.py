"""CPU only. Compare checkpoints on identical recorded pre-update observations."""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import math
import statistics
from pathlib import Path
import torch
from watch import RUNS, ROOT
from compare import emit
from training.nedo_fb.gain import MultiplicativeGNN, graph_inputs, graph_transpose
from training.nedo_fb.variants import Variant

torch.set_num_threads(2)


class Graph:
    def __init__(self, a):
        i, j = a["edges"]
        self.row = torch.cat([i, j])
        self.col = torch.cat([j, i])
        self.d = a["root"].square()

    def neighbor_mean(self, x):
        return (
            torch.zeros_like(x).index_add_(0, self.row, x.index_select(0, self.col))
            / self.d
        )


def build(name, path=None):
    torch.manual_seed(317)
    m = MultiplicativeGNN() if name == "base" else Variant(name)
    if path:
        data = torch.load(path, map_location="cpu", weights_only=True)
        assert data["protocol"]["probe"] == name
        m.load_state_dict(data["network"])
    return m.eval()


def obs():
    for file in sorted((ROOT / "base/observations").glob("*/*.pt")):
        sample = torch.load(file, map_location="cpu", weights_only=True)
        name, outer = file.stem.rsplit("-", 1)
        sample.update(seed=int(file.parent.name), family=name, outer=int(outer))
        yield sample


def record(m, init, s):
    f, h = s["gradient"] / m.force_unit_N, s["history"]
    q = s["q"]
    root = s["root"]
    i, j = s["edges"]
    graph = Graph(s)
    pin = torch.zeros((1, f.size(1), 1), dtype=torch.bool)
    drive, _ = graph_inputs(f, h, q, graph, root, pin)

    def pred(net, hist):
        return net.vector(f, hist, q, graph, root, pin, diagnostics=True)

    def synth(weight, d):
        return -graph_transpose(((drive @ weight.T) * d) @ weight, graph, root, pin)

    def rel(actual, ref):
        return float((actual - ref).norm() / ref.norm().clamp_min(1e-22))

    def severity(u):
        d = m.step_unit_m * u
        dd = (d[:, i] - d[:, j]).square().sum(-1)
        return math.sqrt(
            max(
                float((dd / s["limit"]).max()),
                float(d.square().sum(-1).max() / s["limit"].max()),
            )
        )

    u, d, z = pred(m, h)
    u0, d0, _ = pred(init, h)
    w = m.carrier.weight
    assert rel(synth(w, d), u) < 1e-5
    holdw = synth(init.carrier.weight, d)
    holdd = synth(w, d0)
    without_history = pred(m, torch.zeros_like(h))[0] if s["outer"] > 1 else u
    mean = synth(w, d.mean(1, keepdim=True))
    return dict(
        seed=s["seed"],
        family=s["family"],
        outer=s["outer"],
        initial_severity=severity(u0),
        severity=severity(u),
        fixed_init_W_severity=severity(holdw),
        fixed_init_D_severity=severity(holdd),
        gain_vs_init=float(u.norm() / u0.norm().clamp_min(1e-22)),
        mean_gate_rel=rel(mean, u),
        init_gate_rel=rel(holdd, u),
        zero_history_rel=rel(without_history, u),
        gain_mean=float(d.mean()),
        gain_min=float(d.min()),
        gain_max=float(d.max()),
        gain_saturated=float(((d < 0.011) | (d > 0.99)).float().mean()),
        max_move_m=m.step_unit_m * float(u.norm(dim=-1).max()),
        max_force_N=m.force_unit_N * float(f.norm(dim=-1).max()),
    )


def specs(name, step, m):
    w = m.carrier.weight
    sv = torch.linalg.svdvals(w)
    beta, rho = m.bounds()
    # Compression under projection, and response at two normalized spatial modes.
    return dict(
        model=name,
        step=step,
        beta=float(beta),
        rho=float(rho),
        W_min=float(sv[-1]),
        W_max=float(sv[0]),
        W_fro=float(w.norm()),
        W_plus=float((w[:, :3] + w[:, 3:]).norm()),
        W_minus=float((w[:, :3] - w[:, 3:]).norm()),
        response_norm=float(m.response.weight.norm()),
        response_bias=float(m.response.bias.abs().mean()),
        stem_norm=float(m.stem.weight.norm()),
        mix_norm=float(m.mix.weight.norm()),
        expand_norm=float(m.expand.weight.norm()),
        reduce_norm=float(m.reduce.weight.norm()),
    )


@torch.inference_mode()
def main():
    samples = list(obs())
    print("fixed observations", len(samples))
    result = []
    meta = []
    for name in RUNS:
        init = build(name)
        meta.append(specs(name, 0, init))
        for path in sorted(Path(name, "run").glob("weights_*.pt")):
            k = int(path.stem[-6:])
            model = build(name, path)
            meta.append(specs(name, k, model))
            if (
                k not in (1000, 6000, 10000, 50000, 100000, 250000, 400000, 500000)
                or not samples
            ):
                continue
            points = [
                dict(model=name, step=k, **record(model, init, a)) for a in samples
            ]
            result.extend(points)
            fresh = [r for r in points if r["outer"] == 1]
            hist = [r for r in points if r["outer"] > 1]
            print(
                name,
                k,
                "fresh fails init,trained,keep W0,keep D0",
                *(
                    sum(r[p] > 1 for r in fresh)
                    for p in (
                        "initial_severity",
                        "severity",
                        "fixed_init_W_severity",
                        "fixed_init_D_severity",
                    )
                ),
                "median norm multiplier,mean gate rel,init gate rel,saturation",
                *(
                    f"{statistics.median(r[p] for r in fresh):.5g}"
                    for p in (
                        "gain_vs_init",
                        "mean_gate_rel",
                        "init_gate_rel",
                        "gain_saturated",
                    )
                ),
                "history_rel",
                f"{statistics.median(r['zero_history_rel'] for r in hist):.5g}"
                if hist
                else "-",
            )
    emit(ROOT / "analysis/weights.csv", meta)
    emit(ROOT / "analysis/fixed_inputs.csv", result)


if __name__ == "__main__":
    main()
