"""Inactive worlds must never dereference incomplete BSR metadata on replay."""

import unittest
import torch

from training.enjade_matrix import apply_cloth_matrix_views


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class MatrixMaskTest(unittest.TestCase):
    def test_replay_skips_invalid_metadata(self):
        rows = torch.tensor([0, 1, 0, 0], dtype=torch.int32, device="cuda")
        metadata = torch.zeros((1, 2), dtype=torch.int32, device="cuda")
        views = (
            rows,
            metadata,
            torch.eye(3, device="cuda").flatten(),
            torch.zeros(3, 6, device="cuda"),
        )
        step = torch.ones((1, 3), device="cuda")
        flag = torch.ones(1, dtype=torch.int32, device="cuda")
        torch.testing.assert_close(apply_cloth_matrix_views(views, step, flag), step)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result = apply_cloth_matrix_views(views, step, flag)
        graph.replay()
        torch.testing.assert_close(result, step)
        flag.zero_()
        metadata.fill_(2147483647)
        graph.replay()
        torch.testing.assert_close(result, torch.zeros_like(step))
