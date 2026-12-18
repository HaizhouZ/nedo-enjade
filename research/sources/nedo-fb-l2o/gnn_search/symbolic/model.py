"""Reference implementation of the symbolically certified comparison family.
Uses the upstream eager interface for the forward map only. No checkpoint needed.
"""

import torch
from nedo.nn.network import (
    MIN_LOG_SCALE,
    LearnedOptimizer,
    MeanGraphBlock,
    NormalizeBackward,
    node_features,
)
from nedo.state import History
from torch import nn

from grammar import Plan


class DiagonalHop(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(96, elementwise_affine=False)
        self.gain = nn.Parameter(torch.zeros(96))

    def forward(self, x, graph):
        return x + self.gain * graph.neighbor_mean(self.norm(x))


class LocalBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(96)
        self.ff = nn.Sequential(nn.Linear(96, 384), nn.GELU(), nn.Linear(384, 96))

    def forward(self, x, graph):
        return x + self.ff(self.norm(x))


class GNN(LearnedOptimizer):
    def __init__(self, plan):
        super().__init__(width=96, depth=0, initial_scale=1.0e-4)
        self.plan = plan
        self.input_encoder[0] = nn.Linear(9 + plan.extra, 96)
        self.blocks = nn.ModuleList(
            {
                "full": lambda: MeanGraphBlock(96),
                "diag": DiagonalHop,
                "local": LocalBlock,
            }[op]()
            for op in plan.blocks
        )
        self.depth = len(self.blocks)

    def forward(self, *, gradient, history, pinned, graph, q):
        feat, g = node_features(gradient=gradient, history=history, pinned=pinned)
        if self.plan.extra:
            k = q.sum(-1, True).masked_fill(pinned[None, :, None], 1.0)
            scale = history.log_scale.exp().clamp_min(torch.finfo(gradient.dtype).tiny)
            load = (g / k) / scale
            feat = torch.cat([feat, load], -1)
            if self.plan.feature == "load_material":
                feat = torch.cat(
                    [feat, (q / k).masked_fill(pinned[None, :, None], 0.0)], -1
                )
        b, n, _ = feat.shape
        z, d = self.encode(feat.flatten(0, 1), graph)
        d = NormalizeBackward.apply(d.view(b, n, 3))
        ctl = self.scale_controller(z.view(b, n, 96).mean(1, keepdim=True))
        s = (
            history.log_scale + NormalizeBackward.apply(ctl).to(history.log_scale.dtype)
        ).clamp_min(MIN_LOG_SCALE)
        out = d * s.exp()
        return out, History(g, out, s)

    def forward_packed(self, *args, **kwargs):
        raise NotImplementedError(
            "The symbolic comparison covers the ordinary forward with q only."
        )

    @torch.no_grad()
    def embed_(self, source):
        """Witness for arbitrary coefficients, not used to run the search."""
        subs = self.plan.embedding(len(source.blocks))
        if subs is None or source.width != 96:
            raise ValueError("no embedding for this baseline")
        self.initial_scale = source.initial_scale
        old = source.input_encoder[0]
        first = self.input_encoder[0]
        first.weight.zero_()
        first.weight[:, :9].copy_(old.weight)
        first.bias.copy_(old.bias)
        self.input_encoder[2].load_state_dict(source.input_encoder[2].state_dict())
        for layer, (mode, idx) in zip(self.blocks, subs):
            if mode == "copy":
                layer.load_state_dict(source.blocks[idx].state_dict())
            else:
                for p in layer.parameters():
                    p.zero_()
        for part in ["output_norm", "direction_head", "scale_head"]:
            getattr(self, part).load_state_dict(getattr(source, part).state_dict())
        return self


BASE = Plan(("full",), "none")
SMALL = Plan(("full", "diag"), "load")
DEEP = Plan(("full", "full"), "load")
