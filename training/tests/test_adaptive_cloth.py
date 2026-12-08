import copy
import random
from types import SimpleNamespace
import unittest

import numpy as np

from training.adaptive_cloth import Curriculum, perturb
from training.clothtransformer_online import Physics
from training.enjade_recorded_rollout import RecordedClip
from training.generate_enjade_dynamic import MOTIONS, drive


class CurriculumTest(unittest.TestCase):
    def test_coverage_resume(self):
        names = list("abcdefghijk")
        c = Curriculum(names, 42)
        first = [c.group(i) for i in range(7)]
        other = Curriculum(names, 23)
        other.restore(copy.deepcopy(c.state()))
        self.assertEqual(
            [c.group(i) for i in range(6, 32)], [other.group(i) for i in range(6, 32)]
        )
        self.assertEqual(set(first + [c.group(i) for i in range(7, 16)]), set(names))

    def test_failure_increases_priority(self):
        c = Curriculum(["x"], 2)
        clip = SimpleNamespace(frames=np.arange(1, 18), meta=dict(family="x"))
        s = SimpleNamespace(
            check=dict(frame=17),
            probe=SimpleNamespace(clip=clip),
            physics=SimpleNamespace(),
        )
        for _ in range(60):
            c.update(
                "x", [s], dict(initial_rms=[0], final_rms=[None], committed=[False])
            )
        self.assertTrue(3 < c.weight(("x", "x", 7)) <= 5)
        rng = random.Random(2)
        self.assertTrue(all(c.frame(clip, rng) in clip.frames for _ in range(500)))

    def test_randomization(self):
        clip = object.__new__(RecordedClip)
        clip.fixed = [(None, False, 0), (None, True, 1)]
        clip.rest = np.zeros((2, 3), dtype=np.float32)
        clip.targets = None
        clip.positions = clip.velocities = np.ones((2, 2, 3), dtype=np.float32)
        clip.materials = [
            dict(thickness=0.001, young=1e5, density=1000.0),
            dict(thickness=1e-5),
        ]
        p = Physics(120, 0.001, 0.0005, 0.0003, 0.0005, 1e5, 1000, 1, 0.5, 900)
        rng = random.Random(42)
        clip.targets = clip.positions.copy()
        hz = set()
        for _ in range(200):
            out, q = perturb(clip, p, rng)
            self.assertTrue(
                0.0002 <= q.gap == q.margin <= 0.001 and 0 < q.fb_width < q.gap
            )
            self.assertTrue(30 <= q.hz <= 480)
            hz.add(q.hz)
            self.assertTrue(8000 <= q.young <= 1e6)
            self.assertTrue(50 <= out.fb_scale <= 150)
            self.assertEqual(q.stiffness, p.stiffness)
            mu = np.asarray(out.friction_pairs)
            np.testing.assert_array_equal(mu, mu.T)
            self.assertTrue(np.all((0 <= mu) & (mu <= 2)))
            self.assertEqual(len(out.sampled_friction), 3)
            self.assertFalse(hasattr(clip, "friction_pairs"))
            self.assertEqual(out.materials[1], clip.materials[1])
            self.assertEqual(out.materials[0]["young"], q.young)
            self.assertEqual(clip.materials[0]["young"], 1e5)
            np.testing.assert_allclose(
                out.timestep(1, 1 / q.hz)[1] / q.hz,
                clip.velocities[1] / p.hz,
                rtol=2e-7,
            )
            self.assertFalse(np.any(out.historical_seed(1)))

        self.assertTrue({30, 480} <= hz)
        clip.fixed = [(None, False, 0), (None, False, 1), (None, True, 2)]
        clip.materials.insert(1, dict(clip.materials[0]))
        out, _ = perturb(clip, p, rng)
        self.assertEqual(len(out.sampled_friction), 7)
        self.assertGreater(len(set(out.sampled_friction)), 4)
        self.assertNotEqual(out.friction_pairs[0][2], out.friction_pairs[1][2])
        self.assertNotEqual(out.friction_pairs[0][-1], out.friction_pairs[1][-1])

    def test_stratified_multilayer_physics(self):
        from training.cloth_randomization import strata, contact_draw
        rng = random.Random(15)
        clip = SimpleNamespace(fixed=[(None, False, 0), (None, False, 1), (None, True, 2)],
                               meta={"family":"human_layered"}, materials=None, targets=True)
        p = Physics(120, .001, .0005, .0003, .0005, 1e5, 1000, 1, .5, 900)
        for size in (8,16):
            batch = [perturb(clip, p, rng, plan) for plan in strata(rng,size)]
            self.assertEqual(min(q.hz for _,q in batch), 30)
            self.assertEqual(max(q.hz for _,q in batch), 480)
            self.assertEqual({int(size*(q.gap-.0002)/.0008) for _,q in batch},set(range(size)))
            for c,q in batch:
                a,b = c.materials[0],c.materials[1]
                for k in ("young","thickness","density","bending_modulus"):
                    self.assertNotEqual(a[k],b[k])
                for m in (a,b):
                    self.assertTrue(8000<=m["young"]<=1e6)
                    self.assertTrue(.0005<=m["thickness"]<=.001)
                old = c.friction_pairs
                t = contact_draw(c,q,rng)
                self.assertNotEqual(old,c.friction_pairs)
                self.assertEqual((q.hz,q.margin,q.gap),(t.hz,t.margin,t.gap))
                self.assertTrue(0<t.fb_width<t.gap and 50<=c.fb_scale<=150)
                self.assertEqual(len(c.sampled_friction),5)

    def test_patterns(self):
        for m in MOTIONS:
            x, r = drive(m, np.arange(241) / 60.0, 1.17, 1.0)
            np.testing.assert_allclose([x[0], r[0]], 0)
            self.assertGreater(np.abs(np.diff(x[-60:], axis=0)).max(), 0)

    def test_rebuild_after_contact_reset(self):
        from unittest.mock import Mock
        from training.enjade_recorded_rollout import advance_recorded_frame
        import torch

        control = torch.zeros(1, 4, dtype=torch.int32)
        rank = torch.ones(4, dtype=torch.int32)
        rows = torch.ones(2, dtype=torch.int32)
        owner = Mock()
        owner.contact.history.previous = torch.tensor([[0, 8, 9]])
        owner.contact.history.rows = torch.tensor([[2, 0, 7]])
        owner.contact.history.control = control
        owner.contact.history.order_rank = rank
        owner.integration.status = torch.zeros(1, 3, dtype=torch.int32)

        def check():
            torch.testing.assert_close(
                owner.contact.history.previous, owner.contact.history.rows
            )
            self.assertTrue((rank == -1).all())
            self.assertTrue((rows == 0).all())
            self.assertEqual(control[0, 3], 1)

        owner.assembly.refresh = (check,)
        owner.refresh_calls = ((), (control.zero_, check))
        probe = SimpleNamespace(
            clip=SimpleNamespace(targets=None),
            quadratic=True,
            assembly_scratch=[(rows, torch.zeros_like(rows))],
        )
        sample = SimpleNamespace(
            probe=probe,
            owner=owner,
            can_continue=True,
            check={"frame": 1},
            recorded_upload=Mock(),
        )
        advance_recorded_frame(sample, 2)
        owner.begin_frame.assert_called_once()

    def test_variable_cost_blocks(self):
        c = Curriculum(["human_vto", "layered"], 71)
        c.planned = {0: "human_vto", 1: "layered", 2: "human_vto"}
        self.assertEqual(c.block(23, 80), ("human_vto", 0, 24, 0))
        self.assertEqual(c.block(24, 80), ("layered", 24, 104, 1))
        self.assertEqual(c.block(103, 80), ("layered", 24, 104, 1))
        self.assertEqual(c.block(104, 80), ("human_vto", 104, 128, 2))

    def test_gradient_metrics(self):
        import torch
        from training.train_enjade_corpus import last_gradient_norms

        original = torch.nn.Module()
        original.body = torch.nn.Linear(2, 1, bias=False)
        original.direction_head = torch.nn.Linear(2, 1, bias=False)
        net = SimpleNamespace(
            original=original, curvature_head=torch.nn.Linear(2, 1, bias=False)
        )
        self.assertEqual(last_gradient_norms(net), {})
        for i, layer in enumerate(
            (original.body, original.direction_head, net.curvature_head), 1
        ):
            layer.weight.grad = torch.tensor([[3.0, 4.0]]) * i
        self.assertEqual(
            last_gradient_norms(net),
            {
                "grad/backbone_last_l2": 5.0,
                "grad/direction_last_l2": 10.0,
                "grad/curvature_last_l2": 15.0,
            },
        )
