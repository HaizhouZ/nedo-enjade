from types import SimpleNamespace as Record
import unittest

import torch

from training.device_step import DeviceStep


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class DeviceStepTest(unittest.TestCase):
    def test_replay_updates_state_and_masks_invalid_meshes(self):
        device = torch.device("cuda:0")
        device_step = DeviceStep(device, capture=True, batch_size=3)
        config = Record(query_radius=1.0, dat_gamma=1.0, iterations=2)
        solver = Record(config=config, model=Record(config=Record(dt=0.25)))
        instances = []
        for size in (35, 66, 81):
            positions = torch.zeros((size, 3), device=device)
            state = Record(
                positions=positions, velocity=torch.zeros_like(positions),
                collision_snapshot=Record(reference=positions),
                iteration=0, frame=0,
            )
            instances.append(Record(solver=solver, state=state, horizon=2, device_counters=None))

        # The third sample is invalid on every pass. Repeat with new tensor addresses.
        for step, codes in enumerate(([5, 1, 8], [3, 3, 8], [5, 1, 8], [11, 11, 8])):
            proposals = []
            for index, instance in enumerate(instances):
                value = 0.5 if index == 0 else 0.125
                result = Record(
                    positions=torch.full_like(instance.state.positions, value),
                    energy=torch.tensor(float("nan") if index == 2 else 0.0, device=device),
                )
                grad = torch.full_like(result.positions, float(index + 1))
                proposals.append((result, grad))
            output, status = device_step.prepare_backward(instances, proposals, measure=True)
            self.assertEqual(status[:-1].tolist(), codes)
            for index, tensor in enumerate(output):
                torch.testing.assert_close(tensor, torch.full_like(tensor, 0.0 if index == 2 else 0.5))
            for index, instance in enumerate(instances):
                actual = instance.device_counters.tolist()
                expected = [0, 0, 2, 2] if index == 2 else [(step + 1) % 2, (step + 1) // 2, 2, 2]
                self.assertEqual(actual, expected)
            if step == 1:
                for (result, _), instance in zip(proposals[:2], instances[:2]):
                    torch.testing.assert_close(instance.state.velocity, result.positions / 0.25)

        self.assertEqual(device_step.replays, 3)

    @unittest.skipUnless(hasattr(torch.cuda.CUDAGraph, "begin_capture_to_if_node"),
                         "CUDA conditional graph support required")
    def test_optimizer_graph_skips_rejected_update(self):
        from training.optimizer_graph import OptimizerGraph

        device = torch.device("cuda:0")
        param = torch.nn.Parameter(torch.ones(4, device=device))
        optimizer = torch.optim.AdamW([param], lr=torch.tensor(0.01, device=device),
                                      capturable=True, fused=True)
        graph = OptimizerGraph((optimizer,), (param,), device)
        for _ in range(3):
            param.grad = torch.ones_like(param)
            graph.step()

        device_step = DeviceStep(device, capture=True, batch_size=2)
        status = torch.tensor([1, 8, 0], device=device, dtype=torch.int32)
        overflow = torch.zeros((), device=device)
        before = param.detach().clone()
        for decisions, bad in (([1, 8], 0), ([1, 1], 1), ([1, 1], 0)):
            status[:2].copy_(torch.tensor(decisions, device=device, dtype=torch.int32))
            overflow.fill_(bad)
            param.grad = torch.ones_like(param)
            device_step.stage_status(status, overflow)
            graph.step(device_step.permit)
            self.assertEqual(device_step.read_status(), [*decisions, bad])
            if bad or 8 in decisions:
                torch.testing.assert_close(param, before, rtol=0, atol=0)
                self.assertEqual(int(optimizer.state[param]["step"]), 3)
            else:
                self.assertTrue(torch.all(param < before))
                self.assertEqual(int(optimizer.state[param]["step"]), 4)
