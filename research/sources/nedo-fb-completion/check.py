"""Independent dense CPU checks of the inverse update and the example from the link."""

import torch
from training.nedo_fb.completion import apply, local_apply

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
torch.manual_seed(317)
A = torch.tensor([[2.0, 1.0, 1.0], [1.0, 3.5, 0.5], [1.0, 0.5, 1.5]])
x = torch.tensor([1 / 3, -1 / 6, -0.5])
s = torch.tensor([-0.5, 0.0, 0.0]).view(1, 1, 3)
y = s @ A
g = (A @ x).view_as(y)
k = torch.ones(1, 1, 1)
raw = torch.zeros(1, 1, 6)
step = -apply(raw, k, s, y, g, "plain")[0].flatten()
alpha = -(step @ (A @ x)) / (step @ (A @ step))
rem = x + alpha * step
base = 0.5 * rem @ A @ rem
torch.testing.assert_close(base, torch.tensor(1 / 24))
raw[..., 1] = torch.log(torch.expm1(torch.log(torch.tensor(2.0)) / 3**0.5))
learned = -apply(raw, k, s, y, g, "plain")[0].flatten()
torch.testing.assert_close(x + learned, torch.zeros_like(x))
print(
    "example plain BFGS best line energy",
    base.item(),
    "completed |x+p|",
    (x + learned).norm().item(),
)
# Test general non-diagonal L against the explicit dense BFGS formula.
B, N = 8, 11
K = torch.rand(B, N, 1) + 1.0
s = torch.randn(B, N, 3)
y = K * (s + torch.randn_like(s))
v = torch.randn_like(s)
raw = torch.randn(B, N, 6)
s[0] = 0.0
y[1] = -s[1]
y[2] = 0.1 * K[2] * s[2]
p, used = apply(raw, K, s, y, v)
assert not used[:3].any() and used[3:].all()
assert (apply(raw, K, s, y, y)[0][used.flatten()] - s[used.flatten()]).norm() < 1.0e-11
eye = torch.eye(3 * N)
errs = []
for i in range(B):
    l = raw[i]
    L = torch.diag_embed(
        torch.nn.functional.softplus(l[:, :3]) / torch.log(torch.tensor(2.0))
    )
    L[:, 1, 0] = l[:, 3]
    L[:, 2, 0] = l[:, 4]
    L[:, 2, 1] = l[:, 5]
    M = torch.block_diag(*((L @ L.mT) / K[i, :, None]).unbind(0))
    u, w = s[i].flatten(), y[i].flatten()
    t = K[i].expand(-1, 3).flatten()
    H = M
    if used[i]:
        V = eye - torch.outer(u, w) / (u @ w)
        c2 = (u @ w).square() / ((u @ (t * u)) * (w @ (w / t)))
        H = torch.outer(u, u) / (u @ w) + c2 * V @ M @ V.mT
        H0 = torch.outer(u, u) / (u @ w) + c2 * V @ torch.diag(1 / t) @ V.mT
        C = torch.linalg.inv(H) - torch.linalg.inv(H0)
        P = eye - torch.outer(u, u) / (u @ u)
        torch.testing.assert_close(C, P @ C @ P, atol=1.0e-8, rtol=1.0e-8)
        torch.testing.assert_close(H @ w, u)
        torch.testing.assert_close(
            torch.linalg.matrix_norm(
                torch.sqrt(t)[:, None] * V / torch.sqrt(t)[None, :], ord=2
            ).square()
            * c2,
            torch.tensor(1.0),
        )
    assert torch.linalg.eigvalsh(H).amin() > 0
    torch.testing.assert_close(H @ v[i].flatten(), p[i].flatten())
    errs.append((H @ v[i].flatten() - p[i].flatten()).abs().max().item())
print("dense reference maximum absolute error", max(errs))
