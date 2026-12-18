"""CUDA graph optimizer adapted from NeDO (Apache-2.0) for this single protocol."""

import math
import torch


def learning_rate(config, step):
    return config.lr_end + (config.lr_start - config.lr_end) * 0.5 * (
        1 + math.cos(math.pi * step / config.steps)
    )


def build_optimizers(network, config):
    rate = learning_rate(config, 0)
    matrix = []
    other = []
    output_ids = {
        id(p)
        for head in (network.direction_head, network.scale_head)
        for p in head[-1].parameters()
    }
    for parameter in network.parameters():
        if parameter.ndim == 2 and id(parameter) not in output_ids:
            matrix.append(parameter)
        else:
            other.append(parameter)
    if config.arm in ("delta","edit"):
        exceptions=[network.memory.dt_bias,network.memory.log_rate]
        if config.arm=="edit":exceptions.append(network.write_rate.bias)
        rest=[p for p in other if all(p is not t for t in exceptions)]
        other=[dict(params=rest),dict(params=exceptions,weight_decay=0.)]
    optimizers = {
        "adamw": torch.optim.AdamW(
            other,
            lr=rate,
            weight_decay=config.weight_decay,
            fused=True,
            capturable=True,
        )
    }
    if matrix:
        optimizers["muon"] = torch.optim.Muon(
            matrix,
            lr=rate,
            weight_decay=config.weight_decay,
            adjust_lr_fn="match_rms_adamw",
        )
    return optimizers


class GraphedOptimizers:
    """Wrap AdamW + compiled Muon with a single CUDA Graph once lazy optimizer states exist."""

    def __init__(self, optimizers, network, device, batch_size: int):
        self.optimizers = optimizers
        self.network = network
        self.device = device
        self.batch_size = batch_size
        self.max_norm=network.cfg.clip_norm
        self.stats=torch.zeros(2,device=device)
        self._graph = None
        self._stream = None
        self._captured_grads = None
        self._warmup_calls = 0

        if "muon" in optimizers:
            optimizer = optimizers["muon"]
            for group in optimizer.param_groups:
                group["lr"] = torch.tensor(float(group["lr"]), device=device)
            optimizer.step = torch.compile(
                optimizer.step, mode="default", fullgraph=True
            )
        if device.type == "cuda" and "adamw" in optimizers:
            for group in optimizers["adamw"].param_groups:
                group["capturable"] = True
                group["lr"] = torch.tensor(float(group["lr"]), device=device)

    def set_lr(self, rate: float):
        for optimizer in self.optimizers.values():
            for group in optimizer.param_groups:
                if isinstance(group["lr"], torch.Tensor):
                    group["lr"].fill_(rate)
                else:
                    group["lr"] = rate

    @torch.no_grad()
    def mean_and_clip(self,gradients,divisor):
        torch._foreach_div_(gradients,divisor)
        if self.max_norm:
            size=torch.stack(torch._foreach_norm(gradients)).norm()
            coef=(self.max_norm/(size+1e-6)).clamp(max=1.)
            torch._foreach_mul_(gradients,coef)
            self.stats[0].add_((coef<1.).float())
            self.stats[1].add_(coef)

    def step(self, gradients, divisor: int):
        if self.device.type != "cuda" or divisor != self.batch_size or not gradients:
            if gradients:
                self.mean_and_clip(gradients, divisor)
            for optimizer in self.optimizers.values():
                optimizer.step()
            return

        if (
            self._graph is not None
            and len(gradients) == len(self._captured_grads)
            and all(a is b for a, b in zip(gradients, self._captured_grads))
        ):
            self._graph.replay()
            return

        if self._warmup_calls < 2:
            # First two steps initialize lazy optimizer states and compile Muon before capture.
            self.mean_and_clip(gradients, divisor)
            for optimizer in self.optimizers.values():
                optimizer.step()
            self._warmup_calls += 1
            return

        # Capture the real step (stream capture records without executing) then replay once.
        self._captured_grads = list(gradients)
        self._stream = torch.cuda.Stream(device=self.device)
        self._stream.wait_stream(torch.cuda.current_stream(self.device))
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph, stream=self._stream):
            self.mean_and_clip(self._captured_grads, self.batch_size)
            for optimizer in self.optimizers.values():
                optimizer.step()
        torch.cuda.current_stream(self.device).wait_stream(self._stream)
        self._graph.replay()
