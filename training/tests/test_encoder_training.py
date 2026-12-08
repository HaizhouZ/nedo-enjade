import copy
import unittest

import torch

from nedo.nn.network import LearnedOptimizer, MeshGraph
from training.encoder_graph import EncoderGraph
from training.triton_graph import SymmetricTritonGraph
from training.triton_layer_norm import FusedLayerNorm, fuse_layer_norms


def compare(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=3e-4, atol=2e-4)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class EncoderTrainingTest(unittest.TestCase):
    def test_layer_norm_backward(self):
        torch.manual_seed(13)
        for shape in [(1, 7), (163, 96), (97, 128), (32771, 96)]:
            ref = torch.nn.LayerNorm(shape[-1], device="cuda")
            fused = FusedLayerNorm(shape[-1], device="cuda")
            fused.load_state_dict(ref.state_dict())
            x = torch.randn(shape, device="cuda", requires_grad=True)
            dy = torch.randn_like(x)
            y_ref, y = ref(x), fused(x)
            compare(y, y_ref)
            for actual, expected in zip(
                torch.autograd.grad(y, (x, fused.weight, fused.bias), dy),
                torch.autograd.grad(y_ref, (x, ref.weight, ref.bias), dy),
            ):
                compare(actual, expected)

    def test_graph_replay_with_changing_topology(self):
        torch.manual_seed(13)
        eager = LearnedOptimizer().cuda()
        with torch.no_grad():
            eager.direction_head[-1].weight.normal_(std=0.03)
        fast = copy.deepcopy(eager)
        fuse_layer_norms(fast)
        self.assertEqual(eager.state_dict().keys(), fast.state_dict().keys())
        graphed = EncoderGraph(fast)
        for step, size in enumerate((4510, 4311, 7579, 3200, 4502, 4510)):
            rows = torch.arange(size, device="cuda")
            adjacent = (rows + step + 1) % size
            edges = torch.stack((torch.cat((rows, adjacent)), torch.cat((adjacent, rows))))
            graph = MeshGraph.build(edges, size)
            topology = SymmetricTritonGraph(graph.neighbors, graph.row_ptr)
            x = torch.randn((size, 9), device="cuda")
            desired = eager.encode(x, topology)
            observed = graphed(x, topology)
            for actual, expected in zip(observed, desired):
                compare(actual, expected)
            grads = [torch.randn_like(out) / size**0.5 for out in desired]
            for net, out in ((eager, desired), (fast, observed)):
                net.zero_grad(set_to_none=True)
                torch.autograd.backward(out, grads)
            for ref, candidate in zip(eager.parameters(), fast.parameters()):
                if ref.grad is not None:
                    compare(candidate.grad, ref.grad)
                    with torch.no_grad():
                        ref.add_(ref.grad, alpha=-0.01)
                        candidate.add_(candidate.grad, alpha=-0.01)
                else:
                    self.assertIsNone(candidate.grad)
            del desired, observed
        self.assertEqual(len(graphed.buckets), 2)
        self.assertEqual(graphed.replays, 6)

    def test_packed_updates_match_independent_meshes(self):
        from training.batch import packed_updates

        torch.manual_seed(11)
        network = LearnedOptimizer().cuda()
        with torch.no_grad():
            network.direction_head[-1].weight.normal_(std=0.03)
            network.scale_head[-1].weight.normal_(std=0.03)

        inputs = []
        for size in (35, 67, 135):
            rows = torch.arange(size, device="cuda")
            edges = torch.stack((torch.cat((rows, rows)), torch.cat(((rows + 1) % size, (rows - 1) % size))))
            graph = MeshGraph.build(edges, size)
            gradient = torch.randn((1, size, 3), device="cuda")
            inputs.append({
                "gradient": gradient, "history": network.initial_history(gradient),
                "pinned": rows % 7 == 0, "graph": graph,
            })

        eager = [network(**item) for item in inputs]
        packed = packed_updates(network, network.encode, inputs)
        for (expected, expected_history), (actual, actual_history) in zip(eager, packed):
            compare(actual, expected)
            compare(actual_history.log_scale, expected_history.log_scale)
        parameters = tuple(network.parameters())
        def gradients(outputs):
            loss = sum(update.square().sum() + history.log_scale.square().sum()
                       for update, history in outputs)
            return torch.autograd.grad(loss, parameters)
        for actual, expected in zip(gradients(packed), gradients(eager)):
            compare(actual, expected)
