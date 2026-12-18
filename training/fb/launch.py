"""Supervise the 500k mixed FB run. Invoke from the repository root."""
import argparse
import json
import os
from pathlib import Path
from training.fb.yielding import requested
import subprocess
import sys

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def prepare(data, output):
    names = (data / 'recorded_roots.txt').read_text().splitlines()
    roots = [data / name for name in names]
    if not names or len(names) != len(set(names)):
        raise ValueError('Invalid recorded_roots.txt')
    validation = {}
    for root in roots:
        with (root / 'manifest.jsonl').open() as file:
            for row in map(json.loads, file):
                if 'file' not in row:
                    continue
                path = root / row['file']
                if not path.is_file():
                    raise FileNotFoundError(path)
                if row.get('split') == 'val':
                    validation[path] = row
    rows = []
    with (HERE / 'panel.jsonl').open() as file:
        for row in map(json.loads, file):
            path = data / row['path']
            record = validation[path]
            if record['family'] != row['source'] or not 0 < row['frame'] < record['frames'] - 1:
                raise ValueError(row)
            rows.append(json.dumps(dict(row, path=str(path))))
    if len(set(rows)) != 47:
        raise ValueError('Expected 47 distinct validation cases')
    panel = output / 'fixed47' / 'panel.jsonl'
    panel.parent.mkdir(parents=True, exist_ok=True)
    contents = '\n'.join(rows) + '\n'
    if panel.exists() and panel.read_text() != contents:
        raise ValueError('Validation panel changed. Use a new output directory.')
    panel.write_text(contents)
    return roots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    output = args.output.resolve()
    roots = prepare(args.data.resolve(), output)
    print(f'Checked {len(roots)} data roots and 47 validation cases', flush=True)
    if args.check_only:
        return
    import torch
    enjade = Path(os.environ.get('ENJADE_ROOT', REPO.parent / 'enjade')).resolve()
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, [REPO, enjade / 'src'])),
               OMP_NUM_THREADS='1')
    def run(module, *argv, monitor=True):
        cmd = [sys.executable, '-u', '-m', 'training.fb.' + module, *argv]
        if monitor:
            directory = output if module == 'train' else output / 'fixed47'
            cmd = [sys.executable, HERE / 'watch.py', directory, '18432', *cmd]
        if requested():
            raise SystemExit(75)
        result = subprocess.run(cmd, cwd=output, env=env)
        if result.returncode == 75 and requested():
            raise SystemExit(75)
        result.check_returncode()

    checkpoint = output / 'checkpoint.pt'
    previous = -1
    while True:
        if checkpoint.exists():
            state = torch.load(checkpoint, map_location='cpu', weights_only=False)
            step, control = state['step'], state['controller']
            if step <= previous:
                raise RuntimeError('Worker made no progress')
            previous = step
            if step == control['next_eval'] and step != control['last_eval']:
                if not (output / 'fixed47' / str(step) / 'replay.jsonl').exists():
                    run('replay')
                run('select_model', monitor=False)
            if step == 500000:
                (output / 'complete').touch()
                return
        run('train', '--recorded-root', *roots, '--output', output,
            *"""--updates 500000 --corrections 30 --batch-size 16 --human-batch-cap 8
            --full-graph --bf16 --smcg --smcg-exact --smcg-supervision vertex --native-fb
            --normalize-backward --reuse-rollouts 80 --recorded-window 128 --continuous-frames
            --source-mix adaptive --online-physics --prefetch-batch --vram-limit-gib 16
            --validate-every 50000 --checkpoint-every 2500 --seed 42
            --muon-lr 1e-4 --adamw-lr 1e-4""".split(),
            *(['--resume'] if checkpoint.exists() else []))
        if not checkpoint.is_file():
            raise RuntimeError('Missing worker checkpoint')


if __name__ == '__main__':
    try:
        main()
    except SystemExit as exc:
        if exc.code == 75 and requested():
            os._exit(75)
        raise
