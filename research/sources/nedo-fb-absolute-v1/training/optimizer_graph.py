"""Replay the fixed-shape matrix and vector optimizer updates."""
import torch


class OptimizerGraph:
    def __init__(self, optimizers, parameters, device):
        self.optimizers = optimizers
        self.parameters = tuple(parameters)
        self.stream = torch.cuda.Stream(device=device)
        self.graph = torch.cuda.CUDAGraph()
        self.static = None
        self.steps = 0
        self.gated = False

    @torch.no_grad()
    def step_eager(self):
        for optimizer in self.optimizers:
            optimizer.step()

    @torch.no_grad()
    def step(self, predicate=None):
        if self.gated and predicate is None:
            self.step_eager()
            return
        gradients = [parameter.grad for parameter in self.parameters]
        if any(gradient is None for gradient in gradients):
            # A missing gradient changes the optimizer's momentum and decay semantics.
            self.step_eager()
            return

        if self.static is None:
            self.static = [torch.empty_like(gradient) for gradient in gradients]
        torch._foreach_copy_(self.static, gradients)
        for parameter, static in zip(self.parameters, self.static):
            parameter.grad = static

        try:
            if self.steps < 3:
                current = torch.cuda.current_stream()
                self.stream.wait_stream(current)
                with torch.cuda.stream(self.stream):
                    self.step_eager()
                current.wait_stream(self.stream)
            elif self.steps == 3:
                with torch.cuda.graph(self.graph, stream=self.stream):
                    if predicate is not None:
                        self.graph.begin_capture_to_if_node(predicate)
                    self.step_eager()
                    if predicate is not None:
                        self.graph.end_capture_to_conditional_node()
                self.gated = predicate is not None
                self.graph.replay()
            else:
                self.graph.replay()
            self.steps += 1
        finally:
            for parameter, gradient in zip(self.parameters, gradients):
                parameter.grad = gradient
