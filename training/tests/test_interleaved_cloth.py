from copy import deepcopy
from itertools import groupby
import unittest

from training.adaptive_cloth import Curriculum
from training.interleaved_cloth import Rotation


class RotationTest(unittest.TestCase):
    sources = [f"cloth{i}" for i in range(8)] + [
        "human_single",
        "human_vto",
        "human_layered",
    ]

    def test_sliding_coverage_and_no_back_to_back(self):
        for seed in range(10):
            c = Curriculum(self.sources, seed)
            r = Rotation(c)
            visits = []
            for t in range(1600):
                source, left = r.peek()
                self.assertEqual(r.peek(), (source, left))
                visits.append(source)
                c.scores[source] = ((t + seed) % 17) / 16
                r.advance()
                if t >= 159:
                    self.assertEqual(set(visits[-160:]), set(self.sources))
            for source, run in groupby(visits):
                self.assertEqual(len(list(run)), 4 if source.startswith("human") else 8)

    def test_resume_inside_adaptive_visit(self):
        c = Curriculum(self.sources, 1337)
        r = Rotation(c)
        for _ in range(11):
            r.peek()
            r.advance()
        state = r.state()
        other = Curriculum(self.sources, 0)
        other.restore(deepcopy(c.state()))
        restored = Rotation(other, state)
        for _ in range(500):
            self.assertEqual(r.peek(), restored.peek())
            r.advance()
            restored.advance()
        self.assertEqual(state["pending"][1], 5)
