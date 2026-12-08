import unittest

import torch

from training.bench_native_smcg import project


class NativeProjectionTest(unittest.TestCase):
    def test_native_residual_and_projected_minimum(self):
        rng = torch.Generator().manual_seed(42)
        a = torch.randn(12, 12, generator=rng, dtype=torch.float64)
        h = a.T @ a + torch.eye(12)
        d, s, b = torch.randn(3, 12, generator=rng, dtype=h.dtype)
        basis = torch.stack((d, s), dim=1)
        expected = basis @ torch.linalg.solve(basis.T @ h @ basis, basis.T @ b)
        step, residual = project(d, s, b, b - h @ d, h @ s)
        torch.testing.assert_close(step, expected)
        torch.testing.assert_close(residual, b - h @ step)
        torch.testing.assert_close(basis.T @ residual, torch.zeros(2, dtype=h.dtype))

    def test_degenerate_history_keeps_pcg_step(self):
        d = torch.tensor([1.0, 2.0, 3.0])
        b = d + 1.0
        r = b - d
        for s in (d, torch.zeros_like(d)):
            step, residual = project(d, s, b, r, s)
            torch.testing.assert_close(step, d)
            torch.testing.assert_close(residual, r)
