"""Compare packed head gradients to independently normalized instances."""
import unittest

import torch

from training.batch import HeadGradient


class HeadGradientTest(unittest.TestCase):
    def test_packed_backward(self):
        for sizes in ([3, 7, 1, 2], [1] * 4):
            x = torch.randn(sum(sizes), 3, requires_grad=True)
            y = HeadGradient.apply(x, sizes)
            torch.testing.assert_close(y, x)
            parts = [torch.randn(n, 3) * scale
                     for n, scale in zip(sizes, (0., 1e-28, 1e28, 1.))]
            y.backward(torch.cat(parts))
            for actual, grad in zip(x.grad.split(sizes), parts):
                expected = grad.double()
                if expected.abs().max():
                    expected /= expected.norm()
                torch.testing.assert_close(actual, expected.float() / len(sizes))

    def test_separate_heads(self):
        direction = torch.randn(5, 3, requires_grad=True)
        control = torch.randn(2, 3, requires_grad=True)
        d = HeadGradient.apply(direction, [2, 3])
        c = HeadGradient.apply(control, [1, 1])
        (d * c.exp()[[0, 0, 1, 1, 1]]).sum().backward()
        for g in (*direction.grad.split([2, 3]), *control.grad.unbind()):
            torch.testing.assert_close(g.norm(), torch.tensor(.5))


if __name__ == "__main__":
    unittest.main()
