"""CUDA graph compatible EMA and fixed-panel learning rate control."""
import torch

DECAY = 0.999
FLOOR = 1e-7

def adjust(state, score):
    """Higher valid count wins. Require a 1% median gain to reset patience."""
    s = dict(state)
    ref = s.get('reference')
    valid, value = score
    if ref is None or valid > ref[0] or (valid == ref[0] and value < .99 * ref[1]):
        s.update(reference=[valid, value], stale=0)
    else:
        s['stale'] += 1
        if s['stale'] >= 3:
            s.update(lr=max(FLOOR, .5 * s['lr']), stale=0)
    return s

class GraphEMA:
    def __init__(self, opts, net, state):
        self.control = state['controller']
        self.spec = dict(mode='fixed47_plateau', factor=.5, patience=3, threshold=.01, floor=FLOOR)
        self.index = torch.tensor(state['step'],device='cuda',dtype=torch.long)
        self.lr = torch.tensor(self.control['lr'],device='cuda',dtype=torch.float32)
        for opt in opts:
            for group in opt.param_groups:
                group['lr'] = self.lr
        previous = state.get('ema', state)
        self.ema = {}
        self.targets, self.live = [], []
        for name,module in [('network', net.original), ('curvature_head',net.curvature_head)]:
            source = module.state_dict()
            assert source.keys() == previous[name].keys()
            self.ema[name] = {}
            for k,v in source.items():
                assert v.is_floating_point()
                shadow = previous[name][k].to(v,copy=True)
                self.ema[name][k] = shadow
                self.targets.append(shadow)
                self.live.append(v)

    @torch.no_grad()
    def advance(self, valid):
        self.index.add_(valid)
        delta = torch._foreach_sub(self.live,self.targets)
        torch._foreach_mul_(delta,valid.float()*(1-DECAY))
        torch._foreach_add_(self.targets,delta)

    def check(self, step):
        if self.index.item()!=step or self.lr.item()!=torch.tensor(self.control['lr']).item():
            raise RuntimeError('Optimizer and EMA steps or rates diverged')
        if not torch.stack([p.isfinite().all() for p in self.targets]).all().item():
            raise RuntimeError('Nonfinite EMA')
