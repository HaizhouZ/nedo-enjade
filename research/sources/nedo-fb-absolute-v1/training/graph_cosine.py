"""One shared CUDA-resident cosine schedule for equal-base optimizers."""

import math
import torch


class GraphCosine:
    def __init__(self, optimizers, step, *, start, stop, base, floor, device="cuda"):
        if not (start <= step <= stop and start < stop and 0 <= floor <= base):
            raise ValueError("Invalid cosine interval or rate")
        self.spec = dict(start=start, stop=stop, base=base, floor=floor)
        self.start = start
        self.rates = torch.tensor(
            [
                floor
                + (base - floor) * (1 + math.cos(math.pi * i / (stop - start))) / 2
                for i in range(stop - start + 1)
            ],
            dtype=torch.float32,
        )
        self.table = self.rates.to(device)
        self.index = torch.tensor([step - start], device=device, dtype=torch.long)
        self.lr = self.table[step - start].clone()
        for opt in optimizers:
            for group in opt.param_groups:
                group["lr"] = self.lr

    @torch.no_grad()
    def advance(self, valid):
        # Captured after both optimizers. Invalid updates consume no schedule entry.
        self.index.add_(valid)
        torch.index_select(self.table, 0, self.index, out=self.lr.view(1))

    def check(self, step):
        if (
            self.index.item() != step - self.start
            or self.lr.item() != self.rates[step - self.start].item()
        ):
            raise RuntimeError(f"CUDA learning rate out of sync at {step}")
