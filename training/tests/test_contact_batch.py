from types import SimpleNamespace
import unittest

import torch

from nedo.collision.hash import Detector
from nedo.config import SolverConfig
from nedo.model import ModelBuilder
from nedo.state import ContactPairs
from training.contact_batch import ContactBatch


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class ContactBatchTest(unittest.TestCase):
    def test_shared_detector_and_independent_queries_match_eager(self):
        device = torch.device("cuda", 0)
        rest = torch.tensor([
            [0., 0., 0.], [1., 0., 0.], [0., 1., 0.],
            [0.1, 0.1, 0.01], [0.9, 0.1, 0.01], [0.1, 0.9, 0.01],
        ], device=device)
        faces = torch.tensor([[0, 1, 2], [3, 4, 5]], device=device)
        model = ModelBuilder(rest, faces).build(filter_rings=0)
        config = SolverConfig(query_radius=0.05, cuda_graph=True)
        empty = ContactPairs(*(torch.empty(0, dtype=torch.int32, device=device) for _ in range(4)))
        detectors = [Detector(model, config), Detector(model, config)]
        requests = [(0, rest), (1, rest), (0, rest + torch.tensor(
            [[0., 0., 0.]] * 3 + [[0., 0., 0.2]] * 3, device=device,
        ))]
        expected = [detectors[i].detect(x, config.query_radius) for i, x in requests]
        batch = ContactBatch()
        states = []
        for i, positions in requests:
            solver = SimpleNamespace(detector=detectors[i], config=config, _empty_pairs=empty)
            state = SimpleNamespace()
            state.collision_snapshot = batch.detect(solver, state, positions)
            states.append(state)
        batch.flush()
        self.assertTrue(any(pair.numel() for pair in expected[0].tensors()))
        for state, eager in zip(states, expected):
            actual = state.collision_snapshot.contacts
            for actual_a, actual_b, expected_a, expected_b in (
                (actual.vertex_ids, actual.face_ids, eager.vertex_ids, eager.face_ids),
                (actual.edge_a, actual.edge_b, eager.edge_a, eager.edge_b),
            ):
                torch.testing.assert_close(
                    (actual_a * 16 + actual_b).sort().values,
                    (expected_a * 16 + expected_b).sort().values,
                )
