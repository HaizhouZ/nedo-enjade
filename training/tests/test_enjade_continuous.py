"""Mixed-batch history lifetime and recorded frame transition tests."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from nedo.state import History
from training.enjade_recorded_rollout import advance_recorded_frame
from training.train_enjade_corpus import seed_history


class ContinuousTest(unittest.TestCase):
    def test_masked_history_keeps_graph_storage(self):
        shape = (3, 5, 3)
        h = History(torch.randn(shape), torch.randn(shape), torch.randn(3, 1, 3))
        tensors = (h.last_gradient, h.last_update, h.log_scale)
        before = [v.clone() for v in tensors]
        pointers = [v.data_ptr() for v in tensors]
        seeds = [torch.randn_like(v) for v in tensors]
        mask = torch.tensor([True, False, True])
        seed_history(h, *seeds, mask)
        for i, v in enumerate((h.last_gradient, h.last_update, h.log_scale)):
            self.assertEqual(v.data_ptr(), pointers[i])
            torch.testing.assert_close(v[mask], before[i][mask])
            torch.testing.assert_close(v[~mask], seeds[i][~mask])

    def test_advance_preserves_world_and_rejects_gaps(self):
        owner = Mock()
        owner.integration.status = torch.ones(1, 3, dtype=torch.int32)
        upload = Mock()
        sample = SimpleNamespace(owner=owner, probe=SimpleNamespace(
            clip=SimpleNamespace(targets=[None, None, 'next'])),
            recorded_upload=upload, check={'frame': 1}, can_continue=True)
        with patch('training.enjade_cloth_gradient.refresh_cloth_force') as refresh:
            advance_recorded_frame(sample, 2)
            upload.assert_not_called()
            upload.target_only.assert_called_once_with('next')
            owner.begin_frame.assert_called_once()
            refresh.assert_called_once_with(owner, 1)
            with self.assertRaises(ValueError):
                advance_recorded_frame(sample, 3)
            sample.can_continue = False
            with self.assertRaises(ValueError):
                advance_recorded_frame(sample, 2)
