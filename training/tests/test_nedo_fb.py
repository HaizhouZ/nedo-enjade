"""Regression tests for the public NeDO-FB protocol, without an enjade installation."""

import math
import tempfile
import unittest
from pathlib import Path
import torch

from training.nedo_fb.model import (
    History,
    NormalizeBackward,
    build_model,
    features,
    load_eval,
)
from training.nedo_fb.protocol import CONFIG, read, save


class EmptyGraph:
    @staticmethod
    def neighbor_mean(x):
        return torch.zeros_like(x)


class TestNeDOFB(unittest.TestCase):
    def test_unbounded_history_and_per_instance_rms(self):
        g = torch.zeros(2, 129, 3)
        g[:, 0, 0] = torch.tensor([1.0, 1000.0])
        g[:, -1] = 1e6
        pinned = torch.arange(g.size(1)) == 128
        hist = History(2 * g, torch.full_like(g, 12.0), torch.zeros(2, 1, 3))
        x, masked = features(g, hist, pinned)
        self.assertEqual(x[:, -1].count_nonzero().item(), 0)
        self.assertEqual(masked[:, -1].count_nonzero().item(), 0)
        torch.testing.assert_close(x[0], x[1])
        self.assertAlmostEqual(x[0, 0, 0].item(), math.sqrt(384), places=5)
        torch.testing.assert_close(x[..., 3:6], x[..., :3] * 2)
        torch.testing.assert_close(x[:, :-1, 6:], torch.full_like(g[:, :-1], 12.0))

    def test_zero_grad_and_linear_heads(self):
        net = build_model("cpu")
        g = torch.zeros(1, 4, 3)
        h = net.initial_history(g)
        pinned = torch.zeros(4, dtype=torch.bool)
        self.assertEqual(features(g, h, pinned)[0].count_nonzero().item(), 0)
        with torch.no_grad():
            net.direction_head[-1].bias.fill_(3.0)
            net.scale_head[-1].bias.fill_(2.0)
            dx, h1 = net(gradient=g, history=h, pinned=pinned, graph=EmptyGraph())
            torch.testing.assert_close(h1.log_scale, h.log_scale + 2.0)
            torch.testing.assert_close(
                dx, torch.full_like(g, 3 * CONFIG.initial_scale * math.exp(2))
            )
            _, h2 = net(gradient=g, history=h1, pinned=pinned, graph=EmptyGraph())
            torch.testing.assert_close(h2.log_scale, h.log_scale + 4.0)
            torch.testing.assert_close(h1.last_update, dx)

    def test_normalize_backward(self):
        g = torch.tensor([[[3.0, 4.0]], [[0.0, 0.0]], [[1e24, 0.0]]])
        x = torch.zeros_like(g, requires_grad=True)
        NormalizeBackward.apply(x).backward(g)
        torch.testing.assert_close(
            x.grad, torch.tensor([[[0.6, 0.8]], [[0.0, 0.0]], [[1.0, 0.0]]])
        )

    def test_weights_reject_unmarked_or_mismatched_protocol(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "weights.pt"
            data = dict(network=build_model("cpu").state_dict(), step=50)
            save(p, **data)
            net, step = load_eval(p, "cpu")
            self.assertFalse(net.training)
            self.assertEqual(step, 50)
            for k, v in net.state_dict().items():
                torch.testing.assert_close(v, data["network"][k])
            for metadata in ({}, dict(protocol=dict(CONFIG.metadata(), heads="tanh"))):
                torch.save(dict(**metadata, **data), p)
                with self.assertRaisesRegex(ValueError, "protocol"):
                    read(p)
