import unittest

import torch

from training.graph_cosine import GraphCosine


class GraphCosineTest(unittest.TestCase):
    def test_restore_and_skipped_update(self):
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            with self.subTest(device=device):
                p = torch.nn.Parameter(torch.ones(2, device=device))
                opt = torch.optim.AdamW([p])
                ramp = GraphCosine(
                    [opt], 7, start=5, stop=9, base=1e-4, floor=1e-7, device=device
                )
                lr = opt.param_groups[0]["lr"]
                self.assertAlmostEqual(lr.item(), 5.005e-5, places=10)
                ramp.advance(torch.tensor(False, device=device))
                ramp.check(7)
                ramp.advance(torch.tensor(True, device=device))
                ramp.advance(torch.tensor(True, device=device))
                ramp.check(9)
                self.assertIs(lr, opt.param_groups[0]["lr"])
                self.assertAlmostEqual(lr.item(), 1e-7, places=12)
