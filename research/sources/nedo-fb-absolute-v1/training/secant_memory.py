"""Short, detached within-timestep memory for the NeDO direction network."""
import torch
from nedo.nn.network import LearnedOptimizer, active_energy_features
from nedo.state import History


class FourStepOptimizer(LearnedOptimizer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        assert self.direction_only and not self.scalar_features and self.context_channels == 1
        with torch.random.fork_rng(devices=[]):
            self.input_encoder[0] = torch.nn.Linear(28, self.width, bias=False)

    def forward(self, *, gradient, history, pinned, graph, node_context, local_curvature,
                older, return_pooled=False, return_vertices=False):
        features, raw = active_energy_features(gradient, history, pinned, local_curvature)
        inputs = torch.cat((features, node_context.detach().to(features), older), -1)
        hidden, direction = self.encode(inputs.flatten(0, 1), graph)
        direction = direction.reshape_as(raw)
        hidden = hidden.reshape(*raw.shape[:2], self.width)
        # Difference in the original normalized, soft-clipped coordinates.
        pair = torch.cat((features[..., :3] - features[..., 3:6], features[..., 6:9]), -1)
        extra = hidden.mean(1) if return_pooled else hidden
        return direction, History(raw, direction, None), extra.detach(), pair.detach(), features.detach()


def widen(state):
    key = 'input_encoder.0.weight'
    def pad(x):
        assert x.shape == (96, 10)
        return torch.nn.functional.pad(x, (0, 18))
    for obj in (state, state['ema']):
        obj['network'][key] = pad(obj['network'][key])
    muon = state['optimizers'][0]
    buf = muon['state'][muon['param_groups'][0]['params'][0]]
    buf['momentum_buffer'] = pad(buf['momentum_buffer'])
    return state


@torch.no_grad()
def retain_first_two(older, age, pair, keep):
    """Save secants 1 and 2 after their use as the current pair. Age 0 is the seed."""
    for slot in range(2):
        dst = older[..., 6*slot:6*(slot+1)]
        dst.copy_(torch.where(keep & (age == slot+1), pair, dst))
    age.copy_(torch.where(keep, (age+1).clamp_max(3), 0))
    older.masked_fill_(~keep, 0)
