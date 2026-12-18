"""CPU local interventions only, no change in saved model."""

import csv, torch, statistics as st, sys
from pathlib import Path

sys.path.insert(0, "../nedo-fb-gain-ablation")
from drift import obs, build, Graph
from training.nedo_fb.gain import graph_inputs, graph_transpose
from torch.nn.functional import leaky_relu


@torch.no_grad()
def check():
    samples = [s for s in obs() if s["outer"] > 1]
    rows = []
    old = Path("../nedo-fb-gain-ablation/base/run")
    w0 = build("base", old / "weights_006000.pt").response.weight.norm().item()
    for step in (1000, 6000, 50000, 100000):
        m = build("base", old / f"weights_{step:06d}.pt").double()
        for s in samples:
            f = s["gradient"].double() / m.force_unit_N
            h = s["history"].double()
            pin = torch.zeros(1, f.shape[1], 1, dtype=torch.bool)
            graph = Graph(s)

            def logits(h):
                drive, x = graph_inputs(
                    f, h, s["q"].double(), graph, s["root"].double(), pin
                )
                a = m.mix(leaky_relu(m.stem(x), 0.1))
                b = a + m.reduce(leaky_relu(m.expand(a), 0.1))
                return b @ m.response.weight.T, m.carrier(drive)

            x, z = logits(h)
            y, _ = logits(h * 0)
            for mode in ["as_is", "no_bias", "weight_6k_norm", "both"]:
                alpha = (
                    1.0
                    if mode in ["as_is", "no_bias"]
                    else w0 / m.response.weight.norm()
                )
                b = m.response.bias if mode in ["as_is", "weight_6k_norm"] else 0.0

                def act(v):
                    gain = m.floor + (1 - m.floor) * torch.sigmoid(alpha * v + b)
                    return graph_transpose(
                        (gain * z) @ m.carrier.weight, graph, s["root"].double(), pin
                    )

                d = act(x)
                hist = float((act(y) - d).norm() / d.norm())
                rows.append(
                    dict(
                        step=step,
                        seed=s["seed"],
                        family=s["family"],
                        outer=s["outer"],
                        mode=mode,
                        history=hist,
                        logit_difference=float(
                            (alpha * (x - y)).square().mean().sqrt()
                        ),
                    )
                )
        for mode in ["as_is", "no_bias", "weight_6k_norm", "both"]:
            part = [r for r in rows if r["step"] == step and r["mode"] == mode]
            print(
                step,
                mode,
                *(
                    f"{st.median(r[k] for r in part):.5g}"
                    for k in ["history", "logit_difference"]
                ),
                flush=True,
            )
    with open("audit_gate.csv", "w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    check()
