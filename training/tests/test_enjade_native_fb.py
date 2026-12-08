"""Regression checks for the frozen post-evaluation FB backward path."""
import unittest

import torch

from training.train_enjade_corpus import native_fb_gradient


class NativeFBTest(unittest.TestCase):
    def test_local_potential_derivative_and_valid_mesh_average(self):
        # Independent local quadratic at the scoring point. Its gradient is
        # exactly -RHS there, regardless of the frozen positive curvature.
        delta = torch.randn(3, 4, 3, requires_grad=True)
        rhs = torch.arange(36, dtype=torch.float32).reshape_as(delta)
        rhs[1].mul_(1000.)
        rhs[2].fill_(float("nan"))
        pin = torch.tensor([False, True, False, False])
        valid = torch.tensor([True, True, False])
        y = delta - delta.detach()
        energy = (y[:2, ~pin].square() - rhs[:2, ~pin] * y[:2, ~pin]).sum()
        ref, = torch.autograd.grad(energy, delta)
        ref[:2] /= 2 * ref[:2].square().mean((1, 2), keepdim=True).sqrt()
        out = native_fb_gradient(rhs.requires_grad_(), pin, valid)
        self.assertFalse(out.requires_grad)
        torch.testing.assert_close(out, ref)

    def test_graph_reads_new_rhs(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        with torch.cuda.stream(torch.cuda.Stream()):
            rhs = torch.randn(2, 5, 3, device="cuda")
            pinned = torch.zeros(5, device="cuda", dtype=torch.bool)
            active = torch.ones(2, device="cuda", dtype=torch.bool)
            native_fb_gradient(rhs, pinned, active)
            capture = torch.cuda.CUDAGraph()
            with torch.cuda.graph(capture, stream=torch.cuda.current_stream()):
                out = native_fb_gradient(rhs, pinned, active)
            rhs.neg_()
            active[1] = False
            capture.replay()
            torch.testing.assert_close(out[0], -rhs[0] / rhs[0].square().mean().sqrt())
            torch.testing.assert_close(out[1], torch.zeros_like(out[1]))
