import torch
from training.nedo_fb.policy import response, Policy


class Graph:
    def neighbor_mean(self, x):
        return (x.roll(1, 0) + x.roll(-1, 0)) * 0.5


torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
torch.manual_seed(317)
net = Policy().classical_()
g = torch.randn(1, 124, 3)
h = torch.randn_like(net.initial_history(g))
h[:, :4] = 0.0
q = torch.rand_like(g) + 0.05
k = q.sum(-1, keepdim=True)
h[:, 4, :] = 0.0
h[:, 4, 3:6] = 0.1
h[:, 4, :3] = g[:, 4] - 4 * k[:, 4] * h[:, 4, 3:6]
s, use, fit = response(g, h, k)
assert (s > 0).all() and (s * k <= 1 + 1.0e-14).all()
torch.testing.assert_close(s[:, 4], 1 / (4 * k[:, 4]))
torch.testing.assert_close(s[:, :4], 1 / k[:, :4])
y = torch.zeros_like(g, dtype=torch.bool)
d, c, a = net(
    gradient=g,
    history=h,
    q=q,
    graph=Graph(),
    root=None,
    pinned=y[..., :1],
    details=True,
)
torch.testing.assert_close(d, -s * g)
assert net.bounds()[1] < 1.0e-12
print(
    "guarded BB2 exact weight witness |d+tau*g|_inf",
    float((d + s * g).abs().max().detach()),
    "row norm error",
    float(net.bounds()[1]),
)
for M, L in [(0.1, 10.0), (1.0e3, 1.0), (1.0, 1.0e-3)]:
    h1 = h.clone().unflatten(-1, (4, 6))
    h1[..., :3] *= M / L
    h1[..., 3:] *= L
    t, u, f = response(g * (M / L), h1.flatten(-2), k * (M / L**2))
    torch.testing.assert_close(t, s * (L**2 / M))
    assert torch.equal(u, use) and torch.equal(f, fit)
print("scale and branch tests passed")
