"""Step selection for native FB with a learned direction."""
import unittest

import torch

from training.smcg_step import smcg_step


class SMCGTest(unittest.TestCase):
    def test_first_step_ignores_cross_frame_secant(self):
        direction = torch.tensor([[[1., 0., 0.]]])
        gradient = torch.tensor([[[2., 4., 0.]]])
        zero = torch.zeros_like(direction)
        diagonal = torch.full_like(direction, 2.)
        for old in (zero, gradient * 100):
            dx = smcg_step(direction, gradient, old, zero, diagonal)
            torch.testing.assert_close(dx, -direction / 1.0001)

    def test_second_basis_and_degenerate_history(self):
        direction = torch.tensor([[[1., 0., 0.]]] * 3, requires_grad=True)
        gradient = torch.tensor([[[2., 4., 0.]]] * 3)
        last_step = torch.tensor([[[0., 1., 0.]], [[1., 0., 0.]], [[0., 0., 0.]]])
        diagonal = torch.full_like(direction, 2.)
        dx = smcg_step(direction, gradient, gradient - 2 * last_step, last_step, diagonal)
        torch.testing.assert_close(dx[0], -gradient[0] / (2 * 1.0001))
        torch.testing.assert_close(dx[1:], -direction[1:] / 1.0001)
        dx.square().sum().backward()
        self.assertTrue(torch.isfinite(direction.grad).all())

    def test_projected_step_dense_value_and_backward(self):
        from training.smcg_step import projected_basis, projected_step

        rng = torch.Generator().manual_seed(41)
        def rand(*size):
            return torch.randn(*size, generator=rng, dtype=torch.float64)

        d = rand(3, 4, 3).requires_grad_()
        s, g, upstream = rand(*d.shape), rand(*d.shape), rand(*d.shape)
        s[0].zero_()
        s[1] = d[1].detach()
        a = rand(3, 12, 12)
        a = a.mT @ a + torch.eye(12)
        u, v, second = projected_basis(d, s)
        basis = torch.stack([u.flatten(1), v.flatten(1)], dim=2)
        actions = a @ basis
        dx = projected_step(u, v, second, g, *(x.reshape_as(d) for x in actions.detach().unbind(2)))
        expected = []
        for i, size in enumerate((1, 1, 2)):
            b = basis[i, :, :size]
            h = b.T @ a[i] @ b
            h = h + 1e-4 * h.diagonal().max() * torch.eye(size, dtype=h.dtype)
            expected.append(b @ torch.linalg.solve(h, -b.T @ g[i].flatten()))
        ref = torch.stack(expected).reshape_as(d)
        torch.testing.assert_close(dx, ref)
        actual_grad, = torch.autograd.grad(dx, d, upstream, retain_graph=True)
        expected_grad, = torch.autograd.grad(ref, d, upstream)
        torch.testing.assert_close(actual_grad, expected_grad)
