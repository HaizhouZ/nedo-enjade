"""Verify the homogeneous coordinates and the actual training VJP in fp64."""

from pathlib import Path
import sys, torch
from training.nedo_fb.action import ActionGNN, VectorAction
from training.nedo_fb.gain import balanced_vjp

sys.path.insert(0, "../nedo-fb-scale-goal/multiplicative")
from check import Mesh

torch.set_num_threads(1)
torch.manual_seed(317)
kind = (
    torch.load(Path(sys.argv[1]), map_location="cpu", weights_only=True)["protocol"][
        "probe"
    ]
    if len(sys.argv) > 1
    else "vector"
)
net = (
    VectorAction() if kind == "vector" else ActionGNN(anchored=kind == "anchored")
).double()
if len(sys.argv) > 1:
    net.load_state_dict(
        torch.load(Path(sys.argv[1]), map_location="cpu", weights_only=True)["network"]
    )
batch = 8
graph = Mesh(torch.float64, batch)
fixed = torch.arange(graph.n) == 5
force = torch.randn(batch, graph.n, 3, dtype=torch.float64)
q = torch.rand_like(force) * 500
history = torch.randn_like(net.initial_history(force))
history[..., 18:] = 0
history.unflatten(-1, (4, 6))[..., 3:] *= 1e-3


def run(g=force, h=history, k=q, trace=False):
    return net(
        gradient=g,
        history=h,
        q=k,
        graph=graph,
        root=graph.root,
        pinned=fixed,
        trace=trace,
    )


d, views = run(trace=True)
torch.testing.assert_close(d, run())
assert run(g=force * 0).count_nonzero() == 0
assert d[:, fixed].count_nonzero() == 0


def err(x, y):
    return float(((x - y).norm() / y.norm()).detach())


def compare(x, y):
    torch.testing.assert_close(x, y, atol=1e-18, rtol=1e-9)
    return err(x, y)


test = []
for c in (1.0e-6, 0.5, 2.0, 1.0e6):
    test.append(compare(run(force * c, history * c) / c, d))
    h = history.clone()
    h.unflatten(-1, (4, 6))[..., :3] *= c
    test.append(compare(run(force * c, h, q * c), d))
    test.append(compare(run(force * c, history * 0) / c, run(h=history * 0)))
    h = history.clone()
    h.unflatten(-1, (4, 6))[..., :3] /= c
    h.unflatten(-1, (4, 6))[..., 3:] *= c
    test.append(compare(run(force / c, h, q / (c * c)) / c, d))
if kind == "vector":
    rot = force.new_tensor([[0.36, 0.48, -0.8], [-0.8, 0.6, 0.0], [0.48, 0.64, 0.6]])
    torch.testing.assert_close(rot.T @ rot, torch.eye(3, dtype=rot.dtype))
    test.append(
        compare(
            run(force @ rot, (history.unflatten(-1, (8, 3)) @ rot).flatten(-2)), d @ rot
        )
    )
grad = torch.randn_like(force)
sums, raw, units = balanced_vjp(d, views, grad)
checks = []
for j in range(batch):
    u = run()
    ref = torch.cat(
        [
            x.flatten()
            for x in torch.autograd.grad(u[j], list(net.parameters()), grad[j])
        ]
    )
    checks.append(compare(raw[j], ref))
torch.testing.assert_close(torch.cat([p.flatten() for p in sums]), units.sum(0))
print(
    "weights",
    sum(p.numel() for p in net.parameters()),
    "scale error max",
    max(test),
    "VJP error max",
    max(checks),
)
