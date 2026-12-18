import sys
import torch
from training.nedo_fb.model import History, build_model, load_eval


class Graph:
    def neighbor_mean(self, x):
        a = x.view(-1, 3, x.shape[-1])
        return ((a.roll(-1, 1) + a.roll(1, 1)) * 0.5).flatten(0, 1)


torch.manual_seed(317)
net = (
    load_eval(sys.argv[1], "cpu")[0] if len(sys.argv) > 1 else build_model("cpu")
).double()
g, old, v, av, z, e = torch.randn(6, 2, 3, 3, dtype=torch.double)
R = torch.linalg.qr(torch.randn(3, 3, dtype=torch.double))[0]


def move(f, h, r, warm):
    return net(
        gradient=g @ r * f,
        action=av @ r * f * warm,
        local=z @ r * (f / h),
        defect=e @ r * (f / h),
        history=History(old @ r * f * warm, v @ r * (f / h) * warm),
        pinned=torch.zeros(3, dtype=torch.bool),
        graph=Graph(),
    )[0]


I = torch.eye(3, dtype=torch.double)
for warm in (0, 1):
    base = move(1, 1, I, warm)
    assert base.norm() > 0
    for f, h in [(2, 1), (1, 2), (2, 2), (1e-4, 1e3), (1e4, 0.03)]:
        torch.testing.assert_close(
            move(f, h, R, warm) / (f / h), base @ R, rtol=1e-9, atol=1e-10
        )
    print("scale and orthogonal covariance OK, history", warm)
base.square().sum().backward()
assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())
