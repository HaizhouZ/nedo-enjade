"""Compare the two conditional optimizers against PyTorch's public Muon API."""

import copy
import unittest

import torch

from training.batched_muon import BatchedMuon, TorchMuon


class MuonTest(unittest.TestCase):
    def test_default_weight_decay_and_skip(self):
        for cls in (TorchMuon, BatchedMuon):
            p = torch.ones(3, 96)
            opt = cls([p], lr=1e-4)
            self.assertEqual(opt.param_groups[0]["weight_decay"], 0.1)
            p.grad = torch.zeros_like(p)
            opt.step(enabled=torch.tensor(True))
            torch.testing.assert_close(p, torch.full_like(p, 0.99999), rtol=0, atol=0)
            before = p.clone()
            p.grad.fill_(float("nan"))
            opt.step(enabled=torch.tensor(False))
            self.assertTrue(torch.equal(before, p))
            self.assertEqual(opt.state[p]["momentum_buffer"].count_nonzero().item(), 0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_graph_matches_reference_with_state(self):
        with torch.cuda.stream(torch.cuda.Stream()):
            for cls in (TorchMuon, BatchedMuon):
                for nesterov, rule in (
                    (True, None),
                    (False, "match_rms_adamw"),
                    (True, "spectral_unclamped"),
                ):
                    with self.subTest(
                        optimizer=cls.__name__, nesterov=nesterov, adjustment=rule
                    ):
                        self.compare(cls, nesterov, rule)

    def compare(self, cls, nesterov, rule):
        rng = torch.Generator(device="cuda").manual_seed(17)
        ref = [
            torch.randn(shape, device="cuda", generator=rng) * 0.03
            for shape in [(96, 96), (96, 96), (3, 96), (3, 96), (96, 12), (12, 96)]
        ]
        official = torch.optim.Muon(ref, lr=1e-4, nesterov=nesterov, adjust_lr_fn=rule)
        for p in ref:
            p.grad = torch.randn(p.shape, device=p.device, generator=rng)
        official.step()
        params = [p.clone() for p in ref]
        actual = cls(params)
        actual.load_state_dict(copy.deepcopy(official.state_dict()))
        enabled = torch.tensor(False, device="cuda")
        for p in params:
            p.grad = torch.zeros_like(p)
        actual.step(enabled=enabled)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual.step(enabled=enabled)
        for valid in (True, True, False, True, False, True):
            enabled.fill_(valid)
            for p, q in zip(params, ref, strict=True):
                if valid:
                    q.grad.normal_(generator=rng)
                    p.grad.copy_(q.grad)
                else:
                    p.grad.fill_(float("nan"))
            if valid:
                official.step()
            graph.replay()
            for p, q in zip(params, ref, strict=True):
                torch.testing.assert_close(
                    actual.state[p]["momentum_buffer"],
                    official.state[q]["momentum_buffer"],
                    rtol=0,
                    atol=0,
                )
                torch.testing.assert_close(
                    p, q, rtol=0, atol=0 if cls is TorchMuon else 1e-7
                )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_fp32_replay_and_precision_restore(self):
        previous = torch.get_float32_matmul_precision()
        try:
            torch.set_float32_matmul_precision("high")
            with torch.cuda.stream(torch.cuda.Stream()):
                g = torch.Generator(device="cuda").manual_seed(123)
                p = torch.zeros(32, 96, device="cuda")
                p.grad = torch.randn(p.shape, generator=g, device=p.device)
                opt = BatchedMuon(
                    [p], ns_dtype=torch.float32, lr=1.0, weight_decay=0.0, momentum=0.0
                )
                flag = torch.tensor(False, device="cuda")
                opt.step(enabled=flag)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    opt.step(enabled=flag)
                self.assertEqual(torch.get_float32_matmul_precision(), "high")
                flag.fill_(True)
                graph.replay()
                x = p.grad.double()
                x = x / x.norm()
                for _ in range(5):
                    a = x @ x.T
                    x = 3.4445 * x + (-4.775 * a + 2.0315 * (a @ a)) @ x
                self.assertLess(float((p.double() + x).norm() / x.norm()), 1e-4)
        finally:
            torch.set_float32_matmul_precision(previous)
