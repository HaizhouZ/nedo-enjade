"""Optional re-extraction from archived simulator tensors and upstream weights."""
from pathlib import Path
import argparse
import csv
import json
import numpy as np
import torch
from nedo.config import load_checkpoint, inference_weights
from nedo.nn.network import MeshGraph, LearnedOptimizer
from nedo.state import History

out = Path(__file__).resolve().parent / 'data'
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('outputs', type=Path)
parser.add_argument('upstream', type=Path)
args = parser.parse_args()
torch.set_num_threads(6)
torch.set_grad_enabled(False)
official = args.outputs / 'official_mechanism'
frames = list(range(605, 1200, 10))


def load(file):
    return torch.load(file, weights_only=True, map_location="cpu")


class IndependentGraphs:
    def __init__(self, info):
        self.mesh = MeshGraph(info['neighbors'], info['ptr'])

    def neighbor_mean(self, values):
        n = len(self.mesh.row_ptr) - 1
        return torch.cat([self.mesh.neighbor_mean(x) for x in values.split(n)])


def norm(x):
    return x.flatten(1).double().norm(dim=1)


def probe(tag, writer):
    trace = args.outputs / 'contact3/official_spin_audit' / (tag + '_trace')
    graph = IndependentGraphs(load(trace / 'info.pt'))
    state = inference_weights(load_checkpoint(args.upstream / 'checkpoints' / f'2026-12-{tag}.pt'))
    model = LearnedOptimizer(**state['config']['network']).eval()
    model.load_state_dict(state['network'])
    for frame in frames:
        record = load(trace / f'{frame}.pt')
        indices = [1, 4, 14]
        g, h, dx, _, ref, _ = record['buf'][:, indices]
        log_s = record['logs'][indices, :1]
        mask = torch.zeros(g.shape[1], dtype=torch.bool)

        def action(factor):
            d, memory = model(gradient=g, history=History(h * factor, dx, log_s),
                              pinned=mask, graph=graph)
            return d, memory.log_scale

        d0, s0 = action(1.)
        for factor in (.5, 1/1.02, 1/1.01, 1/1.005, 1.005, 1.01, 1.02, 2.):
            d1, s1 = action(factor)
            gain = (s1 - s0).double().exp()
            # First index selects direction, second selects scale.
            a, b, c, d = [norm(x).log() for x in (d0, d1.double() / gain, d0 * gain, d1)]
            direction = ((b - a) + (d - c)) / 2
            scale = ((c - a) + (d - b)) / 2
            torch.testing.assert_close(direction + scale, d - a)
            cos = (d1.double() * d0).sum((1, 2)) / (norm(d1) * norm(d0))
            for i, k in enumerate(indices):
                writer.writerow([tag, frame, k+1, factor, *[float(x[i]) for x in
                    (norm(d0-ref)/norm(ref), cos, d-a, direction, scale)]])


with (out / 'response.csv').open('w') as f, (out / 'replay.csv').open('w') as g, (out / 'spin.csv').open('w') as h:
    response, replay, spin = [csv.writer(s, lineterminator='\n') for s in (f, g, h)]
    response.writerow('id frame step factor replay_err cosine log_norm direction scale'.split())
    replay.writerow('id frame arm updates grad_norm'.split())
    spin.writerow('id arm repeat angle'.split())
    for v in ['05', '08']:
        for mode in ['control', 'within']:
            for n in (1, 2, 3):
                base = official if n == 1 else official / f'repeat{n}'
                angle = json.loads((base / f'{v}_{mode}/summary.json').read_text())['angle']
                spin.writerow([v, mode, n, angle])
        for mode in ['replay', 'direction', 'scale', 'within', 'at_start', 'mild']:
            a = np.load(official / f'fixed_{v}_{mode}/end15.npz')['metrics']
            assert a.shape == (60, 16, 4) and np.isfinite(a).all()
            for k, row in zip(frames, a):
                for j, value in enumerate(row[:, 0]):
                    replay.writerow([v, k, mode, j, float(value)])
        probe(v, response)
