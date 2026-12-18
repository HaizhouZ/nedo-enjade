"""Exercise production SOC-FB primitives with matched changes of physical units."""

from training.pair_contact import activate

activate()
import torch, triton, triton.language as tl
from training.nedo_fb.soc import linearize, merit, dot, natural_increment
from training.nedo_fb.gain import local_unit


@triton.jit
def _test(X, Z, N: tl.constexpr):
    j = tl.program_id(0) * 128 + tl.arange(0, 128)
    g, x, y = tl.load(X + j), tl.load(X + N + j), tl.load(X + 2 * N + j)
    f, a, b, d = linearize(
        g,
        x,
        y,
        tl.load(X + 3 * N + j),
        tl.load(X + 4 * N + j),
        tl.load(X + 5 * N + j),
        tl.load(X + 6 * N + j),
        tl.load(X + 7 * N + j),
        tl.load(X + 8 * N + j),
        tl.load(X + 9 * N + j),
    )
    gg, gx, gy, gl, gu, gv, m0, m1 = merit(
        g,
        x,
        y,
        f[0],
        f[1],
        f[2],
        tl.load(X + 6 * N + j),
        tl.load(X + 7 * N + j),
        tl.load(X + 8 * N + j),
        tl.load(X + 9 * N + j),
    )
    adj = (gl, gu, gv)
    v = (f[0], f[1], f[2], m0, m1, gg - dot(a, adj), gx - dot(b, adj), gy - dot(d, adj))
    for k in tl.static_range(8):
        tl.store(Z + k * N + j, v[k])


def evaluate(a):
    N = a.shape[1]
    y = a.new_empty(8, N)
    _test[(N // 128,)](a, y, N)
    assert y.isfinite().all()
    return y


torch.manual_seed(317)
n = 8192
X = torch.randn((10, n), device="cuda", dtype=torch.float64)
X[:3] *= 0.0004
X[3] = X[3].abs() * 5
X[6] = 10 ** (X[6].tanh() * 1.25 - 4)
X[7] = 0.2 + X[7].abs()
X[8] = X[8].abs() * 0.00025
X[9] = X[9].abs()
X[9, ::7] = 0.0
f = evaluate(X)
print(
    "contacts",
    n,
    "active",
    int((f[0] > 0).sum()),
    "frictionless",
    int((X[9] == 0).sum()),
)


def rel(r, b):
    return float((r - b).norm() / b.norm())


d = torch.randn_like(X[:3]) * 1.0e-4
ad = torch.randn_like(X[:3])
g = torch.randn_like(ad)
q, grad = natural_increment(d, ad, g)
for M, L in [(1.0, 1.0e3), (0.01, 1.0), (13.0, 0.7)]:
    m = M / L
    xx = X * X.new_tensor([L] * 3 + [m] * 3 + [L * L / M, 1.0, L, 1.0])[:, None]
    out = evaluate(xx)
    res = [rel(out[:3] / m, f[:3]), rel(out[3:5] / M, f[3:5]), rel(out[5:] / m, f[5:])]
    qp, gp = natural_increment(d * L, ad * m, g * m)
    res.extend(
        [
            rel((qp + out[3:5].sum()) / M, q + f[3:5].sum()),
            rel((gp + out[5:]) / m, grad + f[5:]),
        ]
    )
    print("energy and length factors", M, L, "recovery, SOC, dSOC, joint, djoint", res)
    assert max(res) < 1.0e-9
    assert rel(local_unit(out[5:].flatten() * L), local_unit(f[5:].flatten())) < 1.0e-10
# Independent derivative check, restricted to directions away from nonsmooth branches.
v = torch.randn_like(X[:3])
eps = 1.0e-9
offset = torch.cat([v, torch.zeros_like(X[3:])]) * eps
fd = (evaluate(X + offset)[3:5] - evaluate(X - offset)[3:5]).sum(0) / (2 * eps)
analytic = (v * f[5:]).sum(0)
print("two-sided recovery VJP error", rel(fd, analytic))
assert rel(fd, analytic) < 1.0e-4
