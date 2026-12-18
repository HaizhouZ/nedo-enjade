import sys
import torch
from training.nedo_fb.model import History, build_model, load_eval, features
from training.nedo_fb.protocol import CONFIG


class Graph:
    def neighbor_mean(self, x):
        a = x.reshape(-1, 3, x.shape[-1])
        return (a.roll(-1, 1) + a.roll(1, 1)).flatten(0, 1) / 2


torch.manual_seed(317)
net = (
    load_eval(sys.argv[1], "cpu")[0] if len(sys.argv) > 1 else build_model("cpu").eval()
)
g, h, v, av, z = torch.randn(5, 2, 3, 3)
g *= 0.1
h *= 0.1
v *= 0.0001
av *= 0.1
z *= 0.0001
mask = torch.tensor([False, False, True])
for mode in ("absolute", "rms", "first_order"):

    def feat(k):
        return features(k * g, av, z, History(k * h, v), mask, mode)[0]

    a, b = feat(1), feat(10)
    torch.testing.assert_close(a[..., :6] * (1 if mode == "rms" else 10), b[..., :6])
    torch.testing.assert_close(a[..., 6:], b[..., 6:])
    assert not a[:, 2].count_nonzero()
    if mode == "first_order":
        assert not a[..., 9:].count_nonzero()
with torch.no_grad():

    def move(g, h, v, av, z):
        return net(
            gradient=g,
            action=av,
            local=z,
            history=History(h, v),
            pinned=mask,
            graph=Graph(),
        )

    dx, hist = move(g, h, v, av, z)
    torch.testing.assert_close(hist.last_gradient[:, :2], g[:, :2])
    torch.testing.assert_close(
        dx[:1], move(g[:1], h[:1], v[:1], av[:1], z[:1])[0], rtol=1e-5, atol=1e-9
    )
    assert not move(0 * g, h, v, av, z * 0)[0].count_nonzero()
    assert not dx[:, 2].count_nonzero() and dx[:, :2].count_nonzero()
    print(
        CONFIG.probe,
        "passed; change for 10x g and previous g with same z and Av",
        float((move(10 * g, 10 * h, v, av, z)[0] - dx).norm() / dx.norm()),
    )
