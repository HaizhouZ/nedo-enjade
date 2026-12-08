import unittest

import torch

from training.train_enjade_corpus import normalized_proposal_gradient


class ProposalBackwardTest(unittest.TestCase):
    def test_matches_average_of_independent_parameter_gradients(self):
        x = torch.arange(36, dtype=torch.float32).reshape(3, 2, 6) / 10
        weight = torch.ones(6, 3, requires_grad=True)
        proposal = x @ weight
        gradient = torch.arange(1, 19, dtype=torch.float32).reshape_as(proposal)
        gradient[1] *= 1e24  # FP32 sum of squares would overflow
        gradient[2] = float("nan")
        upstream = normalized_proposal_gradient(gradient.requires_grad_(), torch.tensor([True, True, False]))
        self.assertFalse(upstream.requires_grad)
        proposal.backward(upstream)
        expected = []
        for xi, gi in zip(x[:2], gradient[:2].detach().double()):
            normalized = gi / gi.square().mean().sqrt()
            expected.append(xi.T @ normalized.float())
        torch.testing.assert_close(weight.grad, torch.stack(expected).mean(0))
        torch.testing.assert_close(upstream[2], torch.zeros_like(upstream[2]))

    def test_floor_and_empty_batch(self):
        g = torch.tensor([0., 1e-14, -1e-14]).view(3, 1, 1).expand(-1, 4, 3)
        out = normalized_proposal_gradient(g, torch.ones(3, dtype=torch.bool))
        torch.testing.assert_close(out, g / 1e-12 / 3)
        empty = normalized_proposal_gradient(g, torch.zeros(3, dtype=torch.bool))
        torch.testing.assert_close(empty, torch.zeros_like(g))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_graph_replay_uses_current_mask_and_magnitude(self):
        with torch.cuda.stream(torch.cuda.Stream()):
            g = torch.randn(8, 1089, 3, device="cuda")
            valid = torch.ones(8, dtype=torch.bool, device="cuda")
            normalized_proposal_gradient(g, valid)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                out = normalized_proposal_gradient(g, valid)
            for count in (8, 3, 0):
                valid[count:] = False
                g.mul_(10)
                g[count:] = float("inf")
                graph.replay()
                ref = torch.zeros_like(g)
                if count:
                    ref[:count] = g[:count] / g[:count].square().mean((1, 2), keepdim=True).sqrt() / count
                torch.testing.assert_close(out, ref)
