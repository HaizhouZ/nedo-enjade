import torch
from .subspace import project, pullback


def check():
    torch.manual_seed(317)
    for dim in [1, 2]:
        for penalty in [0.0, 1.0e-3]:
            dtype = torch.float64
            m = torch.randn(4, 12, 12, dtype=dtype)
            A = m.mT @ m + torch.eye(12, dtype=dtype)
            u, v, b, t = torch.randn(4, 4, 12, 1, dtype=dtype)
            if dim == 1:
                v.zero_()
            u.requires_grad_()
            P = torch.cat([u, v], 2)[:, :, :dim]
            c = torch.linalg.solve(P.mT @ A @ P, P.mT @ b)
            y = P @ c
            loss = (
                (y * (0.5 * A @ y - b)).sum()
                + 0.5 * (y - t).square().sum()
                + penalty * (c[:, 0] - 1).square().sum()
            )
            ref = torch.autograd.grad(loss, u)[0]
            with torch.no_grad():
                step, q, r, alpha, beta, cache = project(u, v, A @ u, A @ v, b)
                grad = pullback(cache, r + step - t, penalty)
                torch.testing.assert_close(step, y, atol=1e-11, rtol=1e-11)
                torch.testing.assert_close(grad, ref, atol=1e-11, rtol=1e-11)
                print(dim, penalty, (grad - ref).abs().max().item())


if __name__ == "__main__":
    check()
