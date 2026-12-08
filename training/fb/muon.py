"""Batch PyTorch Muon's Newton–Schulz iterations for equal oriented shapes."""
from collections import defaultdict
import math

import torch


class BatchedMuon(torch.optim.Muon):
    @torch.no_grad()
    def step(self, *, enabled=None):
        for group in self.param_groups:
            buckets = defaultdict(list)
            for param in group["params"]:
                if param.grad is None:
                    continue
                rows, columns = param.shape
                buckets[min(rows, columns), max(rows, columns)].append(param)

            for parameters in buckets.values():
                buffers = []
                gradients = []
                for param in parameters:
                    state = self.state[param]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(param)
                    buffers.append(state["momentum_buffer"])
                    gradients.append(param.grad)
                if enabled is None:
                    torch._foreach_lerp_(buffers, gradients, 1 - group["momentum"])
                else:
                    for buffer, gradient in zip(buffers, gradients, strict=True):
                        buffer.lerp_(torch.where(enabled, gradient, buffer), 1 - group["momentum"])
                updates = (torch._foreach_lerp(gradients, buffers, group["momentum"])
                           if group["nesterov"] else buffers)
                transposed = [p.shape[0] > p.shape[1] for p in parameters]
                batch = torch.stack([u.T if flip else u for u, flip in zip(updates, transposed)]).bfloat16()
                batch.div_(torch.linalg.vector_norm(batch, dim=(-2, -1), keepdim=True).clamp_min(group["eps"]))

                a, b, c = group["ns_coefficients"]
                for _ in range(group["ns_steps"]):
                    gram = batch @ batch.transpose(-1, -2)
                    polynomial = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
                    batch = torch.baddbmm(batch, polynomial, batch, beta=a)

                lr = group["lr"]
                decay = 1 - lr * group["weight_decay"]
                captured_lr = torch.is_tensor(lr)
                if not captured_lr and enabled is None:
                    torch._foreach_mul_(parameters, decay)
                rule = group["adjust_lr_fn"]
                for p, update, flip in zip(parameters, batch, transposed):
                    rows, columns = p.shape
                    if rule is None or rule == "original":
                        ratio = math.sqrt(max(1, rows / columns))
                    elif rule == "match_rms_adamw":
                        ratio = 0.2 * math.sqrt(max(rows, columns))
                    else:
                        ratio = math.sqrt(rows / columns)
                    update = update.T if flip else update
                    if enabled is not None:
                        effective_lr = enabled.to(p.dtype) * lr
                        p.mul_(1 - effective_lr * group["weight_decay"])
                        p.addcmul_(torch.where(enabled, update, 0), effective_lr * ratio, value=-1.0)
                    elif captured_lr:
                        p.mul_(decay).addcmul_(update, lr * ratio, value=-1.0)
                    else:
                        p.add_(update, alpha=-lr * ratio)
