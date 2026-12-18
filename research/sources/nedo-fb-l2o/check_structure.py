"""CPU checks of the actual policy interface and a common internal nullspace in v1."""

from pathlib import Path
import torch
from training.nedo_fb.policy import Policy, encode, synthesis
from training.nedo_fb.protocol import read

torch.set_num_threads(1)
torch.manual_seed(317)
torch.set_default_dtype(torch.float64)


class Cycle:
    def neighbor_mean(self, x):
        return 0.5 * (x.roll(1, 0) + x.roll(-1, 0))


old = torch.load("pilot/run/weights_006000.pt", map_location="cpu", weights_only=True)[
    "network"
]
u = old["hidden.0.weight"].double()
w = old["hidden.3.weight"].double()
# A reflection in ker(U.T @ W), no such shared left-kernel in the revised readout.
_, _, v = torch.linalg.svd(u.T @ w, full_matrices=True)
n = v[-1]
w2 = w - 2 * torch.outer(w @ n, n)
torch.testing.assert_close(w2.norm(dim=1), w.norm(dim=1))
torch.testing.assert_close(u.T @ w2, u.T @ w)
print(
    "v1 rank",
    int(torch.linalg.matrix_rank(u)),
    "hidden channel nullity",
    len(u) - int(torch.linalg.matrix_rank(u)),
    "norm change of W",
    float((w - w2).norm()),
    "effective max error",
    float((u.T @ (w - w2)).abs().amax()),
)
net = Policy().double()
ck = read(Path("observed/run/weights_006000.pt"))
net.load_state_dict(ck["network"])
g = torch.randn(1, 127, 3)
g[:, :5] = 0
pin = torch.arange(127) == 8
fixed = pin[None, :, None]
h = torch.randn(1, 127, 24)
h[:, 7, 3:6] = 0
q = torch.rand_like(g) + 0.3


def run(g, h, q):
    return net(
        gradient=g, history=h, q=q, pinned=pin, graph=Cycle(), root=None, details=True
    )


d, c, a = run(g, h, q)
assert torch.all(c[a[..., 0] == 0] == 0) and torch.all(d[a[..., 0] == 0] == 0)
active = a[..., 0] > 0
torch.testing.assert_close(d[active] / a[active], c[active])
v, s, l = encode(g, h, q, Cycle(), fixed)
assert v[0, 7, 2].norm() > 0
p = g / q.sum(-1, keepdim=True)
# Check the observed angular channels and reconstruct current-to-past ratios.
r0 = v[:, :, 0] * s[..., 1:2]
r1 = v[:, :, 2]
torch.testing.assert_close(
    (r0 * h[..., :3] - r1 * g)[active],
    torch.zeros_like(p[active]),
    atol=1e-13,
    rtol=1e-12,
)
assert s.abs().amax() <= 1 + 1.0e-12 and v.norm(dim=-1).amax() <= 1 + 1.0e-12
z = torch.randn_like(c).masked_fill(~active[..., None], 0)
lhs = (d - synthesis(a, z)).square().sum()
rhs = (a.square() * (c - z).square()).sum()
torch.testing.assert_close(lhs, rhs)
rot, _ = torch.linalg.qr(torch.randn(3, 3))  # CPU test stimulus only
dd, cc, aa = run(g @ rot, (h.unflatten(-1, (8, 3)) @ rot).flatten(-2), q)
torch.testing.assert_close(dd, d @ rot)
assert net.bounds()[1] < 1.0e-6
print(
    "v3 basis active DOFs",
    3 * int(active.sum()),
    "metric identity abs error",
    float((lhs - rhs).abs().detach()),
    "rotation rel error",
    float(((d @ rot - dd).norm() / dd.norm()).detach()),
    "max row norm error",
    float(net.bounds()[1]),
)
print(
    "recovery of all active coefficients and retention of force at zero movement verified"
)
