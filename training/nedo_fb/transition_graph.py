"""Cache only device work. CPU draws, status, and current targets remain live."""

import torch
from enjade.common import runtime as gpu


def launch(owner, key, fn):
    cache = owner._nedo_graphs if hasattr(owner, "_nedo_graphs") else {}
    owner._nedo_graphs = cache
    stream = torch.cuda.ExternalStream(gpu.current_stream().cuda_stream)
    with torch.cuda.stream(stream):
        if key not in cache:
            graph = torch.cuda.CUDAGraph()
            cap = torch.cuda.Stream()
            with (
                gpu._suspend_capture_gc(),
                torch.cuda.stream(cap),
                gpu.stream(gpu.Stream(handle=cap.cuda_stream)),
            ):
                graph.capture_begin()
                try:
                    fn()
                finally:
                    graph.capture_end()
            cache[key] = graph
        cache[key].replay()
