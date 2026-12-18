"""Old two-head policy with a linear displacement and bounded recurrent write."""
import torch
from nedo.nn.network import LearnedOptimizer, NormalizeBackward, MIN_LOG_SCALE, free_rms, soft_clip
from nedo.state import History

MODEL = "dual-linear-direction-tanh-history-v1"

class HistoryOnly(LearnedOptimizer):
    """last_update stores tanh(d / scale), never the physical displacement."""
    def encode(self, features, graph):
        hidden = self.input_encoder(features.to(self.input_encoder[0].weight.dtype))
        for block in self.blocks:
            hidden = block(hidden, graph)
        hidden = self.output_norm(hidden)
        return hidden, self.direction_head(hidden)

    def forward(self, *, gradient, history, pinned, graph):
        mask = pinned[None, :, None]
        g = gradient.detach().masked_fill(mask, 0)
        rms = free_rms(g, pinned)
        features = torch.cat((soft_clip(g / rms),
                              soft_clip(history.last_gradient.masked_fill(mask, 0) / rms),
                              history.last_update.masked_fill(mask, 0)), -1)
        b,n,_=g.shape
        hidden, raw = self.encode(features.flatten(0, 1), graph)
        u = NormalizeBackward.apply(raw.reshape(b,n,3))
        controller = self.scale_controller(hidden.reshape(b,n,-1).mean(1,keepdim=True))
        log_scale = (history.log_scale + NormalizeBackward.apply(controller).to(history.log_scale.dtype)).clamp_min(MIN_LOG_SCALE)
        # Write u directly through tanh to avoid dividing by a tiny physical scale.
        return log_scale.exp()*u, History(g, u.detach().tanh(), log_scale)

    def forward_packed(self, *args, **kwargs):
        raise NotImplementedError("This experiment uses the batched HistoryOnly.forward path")

def load_policy(saved):
    if saved.get("network_variant") != MODEL:
        raise ValueError("Expected a tanh history checkpoint")
    net=HistoryOnly(**saved['network_args']).cuda().eval()
    net.load_state_dict(saved['network'])
    return net
