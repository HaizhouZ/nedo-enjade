"""CPU checks. Run with python -B wide/test_edge.py from gnn_search."""

import math

import torch
from torch.testing import assert_close

if __package__:
    from .edge import edge
else:
    from edge import edge


def _normalize(A):
    root = A.sum(1).clamp_min(1).sqrt()
    return A / (root[:, None] * root[None, :])


def _fixture():
    rng = torch.Generator(device="cpu").manual_seed(2143)
    a = torch.triu(torch.rand(9, 9, generator=rng) < 0.27, 1).double()
    a[0, 1:-1] = 1
    a[:, -1] = 0
    data = torch.randn(3, 3, 9, 3, generator=rng, dtype=torch.float64)
    return (*data, _normalize(a + a.T))


def test_star():
    # Same center, degree, first moment and leaf norms. Only the leaf axes differ.
    P = _normalize(torch.tensor([[0, 1, 1], [1, 0, 0], [1, 0, 0]]).double())
    a, b, _ = torch.eye(3, dtype=torch.float64)
    x = torch.stack((torch.stack((a, a, -a)), torch.stack((a, b, -b))))
    zero = torch.zeros_like(x)
    assert_close((P @ x)[:, 0], zero[:, 0])
    out = edge(x, zero, zero, P)
    assert out.shape == (2, 3, 3, 3)
    assert_close(out[:, 0, 0], torch.stack((a / 6, a / 3)))
    assert_close(out[:, :, 1:], torch.zeros_like(out[:, :, 1:]))


def test_units_and_symmetry():
    x, h, s, P = _fixture()
    y = edge(x, h, s, P)
    for scale in (1e-100, 1e100):
        assert_close(edge(x * scale, h * scale, s * scale, P) / scale, y)
    # Rotation and reflection, with translation canceled in displacement inputs.
    frame = x.new_tensor([[0.6, 0.8, 0], [-0.8, 0.6, 0], [0, 0, -1]])
    origin = x.new_tensor([2, -3, 4])
    rotated = [(v @ frame + origin) - origin for v in (x, h, s)]
    assert_close(edge(*rotated, P), y @ frame)
    order = torch.tensor([3, 8, 2, 7, 5, 6, 1, 4, 0])
    assert_close(
        edge(x[:, order], h[:, order], s[:, order], P[order][:, order]),
        y[:, order],
    )
    assert_close(y[:, -1], torch.zeros_like(y[:, -1]))
    for b in range(len(x)):
        assert_close(edge(x[b:b+1], h[b:b+1], s[b:b+1], P), y[b:b+1])
    assert_close(edge(x, -h, -s, P)[:, :, 1:], -y[:, :, 1:])
    assert_close(edge(x, s, h, P), y[:, :, [0, 2, 1]])
    assert torch.all(y.square().sum((0, 1, 3)) > 0)


def test_sparse_and_autograd():
    x, h, s, P = _fixture()
    dense = tuple(v.requires_grad_() for v in (x, h, s))
    # Two COO entries per edge deliberately require coalescing.
    coo = P.to_sparse().coalesce()
    sparse = torch.sparse_coo_tensor(
        coo.indices().repeat(1, 2), coo.values().repeat(2) / 2, P.shape
    )
    y = edge(*dense, P)
    z = edge(*dense, sparse)
    assert_close(y, z)
    seed = torch.linspace(-1, 2, y.numel(), dtype=x.dtype).view_as(y)
    gy = torch.autograd.grad(y, dense, seed)
    gz = torch.autograd.grad(z, dense, seed)
    for u, v in zip(gy, gz):
        assert_close(u, v)
        assert torch.isfinite(u).all() and u.norm() > 0
    assert torch.autograd.gradcheck(lambda *args: edge(*args, sparse), dense, fast_mode=True)
    empty = edge(*dense, torch.zeros_like(P).to_sparse())
    assert not empty.any()
    assert all(not v.any() for v in torch.autograd.grad(empty.sum(), dense))


def test_bounds():
    x, h, s, P = _fixture()
    def norm(v):
        return v.flatten(1).norm(dim=1)

    for dtype, big in ((torch.float32, 1e22), (torch.float64, 1e120)):
        for xscale, scale in ((0, 0), (0, big), (1, big), (1, 1 / big), (1, 1)):
            a, b, c = [
                (v.to(dtype) * k).requires_grad_()
                for v, k in zip((x, h, s), (xscale, scale, -scale))
            ]
            y = edge(a, b, c, P.to(dtype))
            assert torch.isfinite(y).all()
            assert all(torch.isfinite(g).all() for g in torch.autograd.grad(y.sum(), (a, b, c)))
            for chan in y.unbind(2):
                assert torch.all(norm(chan) <= (0.25 + 1e-6) * norm(a))
            if not xscale:
                assert not y.any()
    x2 = x.flip(0)
    delta = edge(x, h, s, P) - edge(x2, h, s, P)
    for chan, limit in zip(delta.unbind(2), (1.0, 0.5, 0.5)):
        assert torch.all(norm(chan) <= limit * norm(x - x2) + 1e-12)


def test_large_sparse_star():
    # Cross the chunk boundary without constructing a dense graph.
    n = 33001
    leaf = torch.arange(1, n)
    center = torch.zeros_like(leaf)
    ij = torch.stack((torch.cat((center, leaf)), torch.cat((leaf, center))))
    w = torch.full((2*(n-1),), 1 / math.sqrt(n-1), dtype=torch.float64)
    P = torch.sparse_coo_tensor(ij, w, (n, n)).coalesce()
    x = torch.zeros(1, n, 3, dtype=w.dtype)
    x[:, 0, 0] = 1
    x[:, 1:, 1] = 1
    x.requires_grad_()
    y = edge(x, x, -x, P)
    assert_close(y[0, 0, 0, 0], x.new_tensor(0.5 * (n - 1) / n))
    assert torch.isfinite(torch.autograd.grad(y.sum(), x)[0]).all()


if __name__ == "__main__":
    torch.set_num_threads(1)
    for test in (test_star, test_units_and_symmetry, test_sparse_and_autograd,
                 test_bounds, test_large_sparse_star):
        test()
        print(test.__name__, "passed")
