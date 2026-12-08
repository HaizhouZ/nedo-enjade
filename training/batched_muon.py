"""Batch PyTorch Muon's Newton–Schulz iterations for equal oriented shapes."""

from collections import defaultdict
import math

import torch


class TorchMuon(torch.optim.Muon):
    """Official PyTorch step, with a device-side skip for invalid FB batches."""

    @torch.no_grad()
    def step(self, closure=None, *, enabled=None):
        if enabled is None:
            return super().step(closure)
        if closure is not None:
            raise ValueError("Conditional Muon steps require precomputed gradients")
        # Snapshot only the tensors mutated by Muon. Reading enabled on the host
        # would synchronize every correction and break CUDA Graph capture.
        params = [
            p
            for group in self.param_groups
            for p in group["params"]
            if p.grad is not None
        ]
        saved = [(p, p.clone(), self.state[p].get("momentum_buffer")) for p in params]
        old_buffers = [
            buf.clone() if buf is not None else torch.zeros_like(p)
            for p, _, buf in saved
        ]
        super().step()
        for (p, old, _), before in zip(saved, old_buffers, strict=True):
            buf = self.state[p]["momentum_buffer"]
            torch.where(enabled, p, old, out=p)
            torch.where(enabled, buf, before, out=buf)


class BatchedMuon(torch.optim.Muon):
    def __init__(self, params, *args, ns_dtype=torch.bfloat16, **kwargs):
        if ns_dtype not in (torch.bfloat16, torch.float32):
            raise ValueError("Newton-Schulz precision must be BF16 or FP32")
        super().__init__(params, *args, **kwargs)
        self.ns_dtype = ns_dtype

    @torch.no_grad()
    def step(self, *, enabled=None):
        if self.ns_dtype == torch.bfloat16:
            return self._step(enabled)
        # Capture IEEE GEMMs only inside this optimizer; preserve the model's
        # matmul policy. CUDA Graph replay reuses the selected kernels.
        previous = torch.get_float32_matmul_precision()
        try:
            torch.set_float32_matmul_precision("highest")
            with torch.autocast("cuda", enabled=False):
                return self._step(enabled)
        finally:
            torch.set_float32_matmul_precision(previous)

    def _step(self, enabled):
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
                        buffer.lerp_(
                            torch.where(enabled, gradient, buffer),
                            1 - group["momentum"],
                        )
                updates = (
                    torch._foreach_lerp(gradients, buffers, group["momentum"])
                    if group["nesterov"]
                    else buffers
                )
                transposed = [p.shape[0] > p.shape[1] for p in parameters]
                if group["ns_steps"] >= 100:
                    raise ValueError(
                        "Muon requires fewer than 100 Newton-Schulz iterations"
                    )
                a, b, c = group["ns_coefficients"]
                oriented = [
                    u.T if flip else u
                    for u, flip in zip(updates, transposed, strict=True)
                ]
                if oriented[0].shape[0] < 16:
                    # Narrow output projections use different BF16 reduction
                    # kernels in baddbmm. Keep PyTorch's 2D operator sequence.
                    batch = []
                    for u in oriented:
                        x = u.to(self.ns_dtype, copy=True)
                        x.div_(x.norm().clamp_min(group["eps"]))
                        for _ in range(group["ns_steps"]):
                            gram = x @ x.T
                            poly = torch.addmm(gram, gram, gram, beta=b, alpha=c)
                            x = torch.addmm(x, poly, x, beta=a)
                        batch.append(x)
                else:
                    batch = torch.stack(oriented).to(self.ns_dtype)
                    batch.div_(
                        torch.linalg.vector_norm(
                            batch, dim=(-2, -1), keepdim=True
                        ).clamp_min(group["eps"])
                    )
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
                    elif rule == "spectral_unclamped":
                        ratio = math.sqrt(rows / columns)
                    else:
                        raise ValueError(
                            f"Unsupported Muon learning rate adjustment: {rule}"
                        )
                    update = update.T if flip else update
                    if enabled is not None and not captured_lr:
                        # Match torch.optim.Muon rounding: decay first, then add
                        # the BF16 update with a scalar alpha in parameter dtype.
                        candidate = p.mul(decay).add_(update, alpha=-lr * ratio)
                        torch.where(enabled, candidate, p, out=p)
                    elif enabled is not None:
                        effective_lr = enabled.to(p.dtype) * lr
                        p.mul_(1 - effective_lr * group["weight_decay"])
                        p.addcmul_(
                            torch.where(enabled, update, 0),
                            effective_lr * ratio,
                            value=-1.0,
                        )
                    elif captured_lr:
                        p.mul_(decay).addcmul_(update, lr * ratio, value=-1.0)
                    else:
                        p.add_(update, alpha=-lr * ratio)
