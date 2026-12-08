"""Check the Triton AL value and force against an independent disk projection."""
import unittest

import torch
import triton
import triton.language as tl

from training.enjade_al_merit import _prox


@triton.jit
def _probe(X, Out):
    i = tl.arange(0, 8)
    x = tl.load(X + i)
    zero = tl.full((8,), 0., tl.float32)
    normal = (zero, zero, zero + 1.)
    prior = (zero + .2, zero, zero + 2.)
    val, g = _prox((x, zero, zero), normal, (zero, zero, zero), 0., .5,
                   prior, .001, .002, .0001)
    tl.store(Out + i, val)
    tl.store(Out + 8 + i, g[0])


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class ClothMeritTest(unittest.TestCase):
    def test_stick_slide_and_reversal(self):
        x = torch.tensor([0., 1e-6, 4e-6, -1e-5, 1e-5, 4e-5, -4e-5, 1e-3], device="cuda")
        result = x.new_empty(2, 8)
        _probe[(1,)](x, result)
        tau = .01 * .002
        z = (.2 - x.double() / tau).clamp(-1., 1.)
        tangent = -x.double() * z - .5 * tau * (z - .2).square()
        torch.testing.assert_close(result[0] - result[0, 0], tangent.float(), atol=1e-10, rtol=1e-5)
        torch.testing.assert_close(result[1], -z.float(), atol=1e-6, rtol=1e-5)
