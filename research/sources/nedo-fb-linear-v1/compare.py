"""Compare fixed, matched trial frames. Refuse to aggregate unlike observations."""
from pathlib import Path
import json
import statistics
import time

root = Path(__file__).resolve().parent
seeds = (317,731,1217)
folders = [root / f'seed-{seed}' / 'run' for seed in seeds]
def load(path):
    return json.loads(path.read_text())
protocol = load(folders[0] / 'protocol.json')
for seed, run in zip(seeds, folders):
    assert load(run/'protocol.json') == protocol and load(run/'initialization.json')['init_seed']==seed

def tables():
    lines = ['# NeDO-FB linear v1', '', 'All runs start from scratch. Data seed 317, 15 iterations per trial, no line search.', '']
    for run,seed in zip(folders,seeds):
        url = (run.parent/'run_url').read_text().strip()
        lines += [f'- [Initialization {seed}]({url})']
    def table(rows):
        lines.extend(['', '| Metric | 317 | 731 | 1217 |', '|---|---:|---:|---:|'])
        for key,values in rows:
            lines.append('| ' + key + ' | ' + ' | '.join(str(x) for x in values) + ' |')
        lines.append('')
    logs = [[json.loads(s) for s in (p/'train.jsonl').open() if s.endswith('\n')] for p in folders]
    progress = [r[-1]['step'] for r in logs]
    lines.extend(['','## Progress'])
    table([('Updates', progress)])
    common=min(progress)//1000*1000
    logs = [[r for r in log if r['step']<=common] for log in logs]
    if common:
        lines += [f'## Matched training window through update {common}', '', 'Merit and force are sampled from the final batch at each logging interval. Maxima cover logged batches only.']
        peaks=[max(log,key=lambda r:r['merit']) for log in logs]
        table([('Logged merit median',[f"{statistics.median(r['merit'] for r in log):.4g}" for log in logs]),
               ('Max logged merit',[f"{r['merit']:.3g}" for r in peaks]),
               ('SOC at max merit (J)',[f"{r['soc_J']:.3g}" for r in peaks]),
               ('Peak update',[r['step'] for r in peaks]),
               ('Peak scene',[r['source'] for r in peaks]),
               ('Gradient norm at peak',[f"{r['grad_norm']:.3g}" for r in peaks])])
    vals = sorted(set.intersection(*[{p.name for p in d.glob('val_*.json')} for d in folders]))
    for name in reversed(vals):
        data = [load(p/name) for p in folders]
        assert all(d['protocol']==protocol for d in data)
        panels = [{r['family']:r for r in d['records']} for d in data]
        lines += [f"## Trial force RMS at update {data[0]['step']} (N)"]
        rows=[]
        for family in sorted(set.union(*(set(p) for p in panels))):
            rr=[p.get(family,{}) for p in panels]
            keys={(r.get('clip'),r.get('frame')) for r in rr}
            if len(keys)!=1 or None in next(iter(keys)):
                rows.append((family,['Unmatched']*3))
                continue
            vals=[f"{r['force_rms_N']:.5g}" if r.get('valid') and r['outer']==protocol['eval_iterations'] else 'Failed' for r in rr]
            rows.append((f"{family} · frame {rr[0]['frame']}",vals))
        table(rows)
    for step in (400000,450000,500000):
        files = [d / f'rotation_{step}.json' for d in folders]
        if all(p.exists() for p in files):
            results=[load(p) for p in files]
            assert all(d['protocol']==protocol and d['frames_requested']==600 and d['scene']=='sphere-mesh-floor' for d in results)
            lines+=[f'## Rotation at update {step}']
            table([('Valid frames',[sum(r['valid'] for r in d['records']) for d in results]), ('Angle (degrees)',[f"{d['records'][-1]['angle_deg']:.2f}" if d['complete'] else 'Incomplete' for d in results])])
    tmp=root/'comparison.tmp'
    tmp.write_text('\n'.join(lines)+'\n')
    tmp.replace(root/'comparison.md')

while True:
    done=all((p/'evaluated').exists() for p in folders)
    tables()
    if done:
        break
    time.sleep(15)
