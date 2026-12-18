import collections, json, statistics
from pathlib import Path
import math
for path in sorted(Path(__file__).resolve().parent.glob("seed-*/run")):
    log = path / "train.jsonl"
    if not log.exists():
        continue
    lines=[json.loads(s) for s in log.open() if s.endswith('\n')]
    if not lines: continue
    stats = collections.defaultdict(lambda: [0,0,0])
    last = 0
    for row in lines:
        count = row['step']-last
        last=row['step']
        if count<=0:continue
        bucket=stats[row['source']]
        bucket[0]+=count
        bucket[1]+=count/row['steps_per_s']
        bucket[2]+=count*row['backprop_fraction']
    row=lines[-1]
    duration=sum(v[1] for v in stats.values())
    print(path.parent.name, last, 'it/s',round(last/duration,1), 'valid %', round(100*sum(v[2] for v in stats.values())/last,2), 'latest grad norm', round(row['grad_norm'],4), 'max logged merit', '%.2g'%max(x['merit'] for x in lines), 'validations', len(list(path.glob('val_*.json'))))
    print('  ', {k:round(n/t,1) for k,(n,t,a) in stats.items()})
    for val in sorted(path.glob('val_*.json'))[-1:]:
        d=json.loads(val.read_text())
        print('  ',val.name,d['complete'],d['families'],d['median_force_rms_N'])
