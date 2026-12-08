import unittest
import torch
from training.smcg_head import Head, decode, encode, distillation_loss


class OnlineSupervisionTest(unittest.TestCase):
    def test_matrix_reconstruction(self):
        u = torch.tensor([[[1.0, 0.0, 0.0]]])
        v = torch.tensor([[[0.0, 1.0, 0.0]]])
        scale = torch.tensor([[6.0, 8.0]])
        encoded = encode(u, v, 2 * u - v, 3 * v - u, scale)
        a, c, h = decode(encoded, scale)
        torch.testing.assert_close(
            torch.stack([a, c, h]), torch.tensor([[2.0], [3.0], [-1.0]])
        )

    def test_teacher_stopped_and_invalid_or_first_round_masked(self):
        h = Head()
        rows = torch.zeros(3, 34)
        rows[:, 25] = torch.tensor([1.0, 0.0, 1.0])
        rows[:, -1] = 1
        rows[-1] = float("nan")
        u = torch.tensor([[[1.0, 0.0, 0.0]]] * 3, requires_grad=True)
        teacher = torch.tensor([[[0.0, 1.0, 0.0]]] * 3, requires_grad=True)
        loss, stats = distillation_loss(
            h, rows, u, teacher, torch.tensor([True, True, False])
        )
        loss.backward()
        self.assertIsNone(teacher.grad)
        self.assertEqual(stats[1], 1)
        self.assertEqual(stats[3], 2)
        self.assertEqual(u.grad[0, 0, 1], -1.0)
        self.assertEqual(u.grad[1:].abs().sum(), 0.0)
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in h.parameters()))

    def test_curvature_only_preserves_fb_gradient(self):
        head = Head()
        direction = torch.randn(4, 3, requires_grad=True)
        proposal = direction.square()
        fb = torch.randn_like(proposal)
        (expected,) = torch.autograd.grad(proposal, direction, fb, retain_graph=True)
        # Even if the feature and label producer tracks direction, neither
        # path may leak curvature supervision into the direction network.
        rows = torch.cat((direction.repeat(1, 11), torch.ones(4, 1)), dim=1)
        loss, stats = distillation_loss(
            head, rows, None, None, torch.ones(4, dtype=torch.bool)
        )
        torch.autograd.backward((proposal, loss), (fb, None))
        torch.testing.assert_close(direction.grad, expected, rtol=0, atol=0)
        self.assertEqual(stats[1], 0)
        self.assertEqual(stats[3], 4)
        self.assertTrue(any(p.grad.abs().sum() > 0 for p in head.parameters()))

    def test_pooled_head_uses_only_detached_hidden_mean(self):
        from nedo.nn.network import LearnedOptimizer, MeshGraph
        from training.smcg_head import PooledHead, label

        net = LearnedOptimizer(width=12, direction_only=True)
        head = PooledHead(net.width)
        g = torch.randn(2, 3, 3)
        graph = MeshGraph.build(
            torch.tensor([[0, 1, 2, 3, 4, 5], [1, 2, 0, 4, 5, 3]]), 6
        )
        hidden = []
        hook = net.output_norm.register_forward_hook(
            lambda m, args, y: hidden.append(y)
        )
        direction, _, pooled = net(
            gradient=g,
            pinned=torch.zeros(3, dtype=torch.bool),
            graph=graph,
            history=net.initial_history(g),
            local_curvature=torch.ones_like(g),
            return_pooled=True,
        )
        hook.remove()
        torch.testing.assert_close(pooled, hidden[0].reshape(2, 3, 12).mean(1))
        self.assertFalse(pooled.requires_grad)
        self.assertTrue(direction.requires_grad)
        u = torch.nn.functional.normalize(direction.flatten(1)).reshape_as(g)
        v = torch.zeros_like(u)
        active = torch.ones(2, dtype=torch.bool)
        # No graph or handcrafted neighborhood statistics needed by this head.
        rows = label(u, v, -g, torch.ones_like(g), None, active, u, v, pooled)
        loss, stats = distillation_loss(head, rows, None, None, active)
        loss.backward()
        self.assertEqual(stats[3], 2)
        self.assertTrue(all(p.grad is None for p in net.parameters()))
        self.assertGreater(head.scale_head[-1].bias.grad[0].abs(), 0)
        self.assertEqual(head.scale_head[-1].bias.grad[1:].abs().sum(), 0)

    def test_vertex_projection_ignores_inactive_padding_and_stops_gradient(self):
        from training.smcg_head import VertexHead, diagonal_scale

        head = VertexHead(12)
        with torch.no_grad():
            head.scale_head[-1].weight.normal_(std=0.1)
        hidden = torch.randn(2, 4, 12, requires_grad=True)
        u = torch.randn(2, 4, 3, requires_grad=True)
        v = torch.randn(2, 4, 3)
        v[0].zero_()
        v.requires_grad_()
        diag = torch.rand_like(u, requires_grad=True)
        y = head(hidden, u, v, diag)
        # Arbitrarily many extra nodes with zero basis support contribute nothing.
        pad = torch.zeros(2, 17, 3)
        padded = head(
            torch.cat((hidden, torch.randn(2, 17, 12)), 1),
            torch.cat((u, pad), 1),
            torch.cat((v, pad), 1),
            torch.cat((diag, torch.ones_like(pad)), 1),
        )
        torch.testing.assert_close(y, padded)
        a, c, h = decode(y, diagonal_scale(u, v, diag))
        self.assertTrue((a * c > h.square()).all())
        y.sum().backward()
        self.assertTrue(all(x.grad is None for x in (hidden, u, v, diag)))
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in head.parameters()))
        self.assertGreater(head.scale_head[-1].weight.grad.norm(), 0)
