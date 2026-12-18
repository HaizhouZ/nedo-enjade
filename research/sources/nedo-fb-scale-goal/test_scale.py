"""CPU metamorphic tests of the actual trained local policy, no enjade."""

import os
from pathlib import Path

os.environ["NEDO_PROBE"] = "robustlocal"
import torch
from training.nedo_fb.model import History, load_eval


class Cycle:
    def __init__(self, b, n):
        self.b, self.n = b, n

    def neighbor_mean(self, x):
        y = x.view(self.b, self.n, -1)
        return ((y.roll(1, 1) + y.roll(-1, 1)) * 0.5).flatten(0, 1)


@torch.no_grad()
def check():
    torch.manual_seed(1103)
    torch.set_num_threads(1)
    net, step = load_eval(Path("robustlocal/run/weights_006000.pt"), device="cpu")
    assert step == 6000
    net = net.double()
    b, n = 4, 11
    g, prev, s = torch.randn((3, b, n, 3), dtype=torch.double)
    g *= 0.5
    s *= 0.001
    g[0, 2] = 0
    g[1] = 0
    k = torch.rand_like(g).mul(500).add(5)
    lsq = torch.rand_like(g[..., 0]).add(0.2).mul(1e-3)
    mask = torch.arange(n) == 10

    def run(g, h, s, k, l):
        k = k.clone()
        k[..., 1] += (k[..., 1] * g.square().sum(-1) / l).pow(1 / 3)
        return net(
            gradient=g,
            scales=k,
            history=History(h, s),
            pinned=mask,
            graph=Cycle(len(g), n),
            root=None,
        )[0]

    dx = run(g, prev, s, k, lsq)
    assert (
        dx[:, mask].count_nonzero()
        == dx[0, 2].count_nonzero()
        == dx[1].count_nonzero()
        == 0
    )
    assert ((dx * g).sum((1, 2))[[0, 2, 3]] < 0).all()

    def compare(a, b):
        torch.testing.assert_close(a, b, atol=1e-12, rtol=1e-10)
        return (a - b).abs().max().item()

    errors = [compare(dx[0:1], run(g[:1], prev[:1], s[:1], k[:1], lsq[:1]))]
    rot = torch.tensor(
        [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=g.dtype
    )
    errors.append(compare(dx @ rot, run(g @ rot, prev @ rot, s @ rot, k, lsq)))
    for stiffness, length in [(1e-3, 1e3), (1e3, 1e-4), (7.0, 1.0), (1.0, 19.0)]:
        force = stiffness * length
        errors.append(
            compare(
                dx * length,
                run(
                    g * force, prev * force, s * length, k * stiffness, lsq * length**2
                ),
            )
        )
    # Identical gradient/history, but q1 and q2 have different optimal next actions.
    # The scales change in the second sample. A condition number of one suffices.
    a = torch.ones_like(g[:1])
    zero = torch.zeros_like(a)

    def cold(stiffness):
        kk = torch.zeros_like(a)
        kk[..., 0] = stiffness
        return run(a, zero, zero, kk, lsq[:1])

    slow, fast = cold(1.0), cold(10.0)
    errors.append(compare(slow, fast * 10))
    print(
        "PASS. K=1 and K=10, same g, no history, update ratio",
        (slow.norm() / fast.norm()).item(),
    )
    print(
        "PASS. pin, exact zero, descent, isolation, axis cycle, coherent change of units. Largest absolute error",
        max(errors),
    )
    print("parameters", sum(t.numel() for t in net.parameters()))


if __name__ == "__main__":
    check()
