import unittest
from types import SimpleNamespace
from training.instance_budget import advance, before_chunk, horizons


class InstanceBudgetTest(unittest.TestCase):
    def test_unlock(self):
        self.assertEqual(horizons(4999), (1,))
        self.assertEqual(horizons(5000), (1, 2))
        self.assertEqual(horizons(30000), (2, 4, 8, 16, 32, 64))
        self.assertEqual(horizons(35000), (4, 8, 16, 32, 64, 128))
        self.assertEqual(horizons(500000), horizons(35000))

    def test_asynchronous_frames(self):
        draws = iter([10, 4, 20, 8, 30, 16])
        batch = [SimpleNamespace(check=dict(frame=1)) for _ in range(3)]
        def reseed(samples, stage, **kw):
            for s in samples:
                s.check = dict(continued=True, frame=s.check['frame']+1)
                s.recorded_window_length += 1
        sampler = SimpleNamespace(rng=SimpleNamespace(choice=lambda _: next(draws)), reseed=reseed)
        for i, due in enumerate([1, 2, 2]):
            before_chunk(batch, sampler, None, 50000, i == 0)
            metrics = dict(committed=[s.remaining == 10 for s in batch], good_chunks=[True]*3)
            self.assertEqual(advance(batch, metrics, 10)['rollout/frames_due'], due)
        self.assertEqual([s.check['frame'] for s in batch], [3, 2, 1])
        self.assertEqual([s.remaining for s in batch], [0, 10, 0])
        self.assertEqual([s.budget for s in batch], [10, 20, 30])

    def test_rejected_chunk_resets_only_failed_instance(self):
        batch = [SimpleNamespace(check=dict(frame=1)) for _ in range(2)]
        draws = iter([30, 8, 20, 16, 10, 4])
        def reseed(samples, stage, **kw):
            self.assertEqual(samples, batch[:1])
            samples[0].check = dict(frame=7, continued=False)
        sampler = SimpleNamespace(rng=SimpleNamespace(choice=lambda _: next(draws)), reseed=reseed)
        before_chunk(batch, sampler, None, 50000, True)
        advance(batch, dict(committed=[False,False], good_chunks=[False,True]), 10)
        before_chunk(batch, sampler, None, 50000, False)
        self.assertEqual([s.new_frame for s in batch], [True,False])
        self.assertEqual([s.budget for s in batch], [10,20])
