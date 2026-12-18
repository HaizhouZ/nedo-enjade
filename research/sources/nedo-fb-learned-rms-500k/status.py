"""Compare like-for-like validation starts to the original global-RMS run."""
from pathlib import Path
import json, statistics, sys
root = Path(__file__).resolve().parent
base = root.parent/'nedo-fb-physical-time-500k'/'run'
current = root/'run'
def lines(folder):
    with (folder/'train.jsonl').open() as fp:
        return [json.loads(line) for line in fp if line.endswith('\n')]
data = lines(current)
stop = min(int(sys.argv[1]),data[-1]['step']) if len(sys.argv)>1 else data[-1]['step']
for records,name in [(data,'learned'),(lines(base),'global')]:
    step=used=elapsed=0
    for row in records:
        if row['step']>stop:break
        n=row['step']-step
        elapsed+=n/row['steps_per_s']
        used+=n*row['backprop_fraction']
        step=row['step']
    print(name, step, 'updates/s',round(step/elapsed,1),'backprop %',round(used/step*100,2))
print('step,local percentage',[(r['step'],round(100*r['rms_local_weight'],3)) for r in data if r['step']<=stop and (r['step']%10000==0 or r['step'] in (1,stop))])
def valid(v,k):
    return {(r['family'],r['clip'],r['frame']):r['force_rms_N'] for r in v[k]
            if r.get('outer')==15 and r.get('valid')}
for path in sorted(current.glob('val_*.json')):
    ref=base/path.name
    if not ref.exists(): continue
    a,b=[json.loads(p.read_text()) for p in [path,ref]]
    if a['step']>stop: continue
    for k in ['records','warm_records']:
        u,v=valid(a,k),valid(b,k)
        common=u.keys()&v.keys()
        print(a['step'],k,'valid learned/global',len(u),len(v),'matched',len(common),end=' ')
        if not common:
            print()
            continue
        print('N median learned/global',*(round(statistics.median(t[i] for i in common),6) for t in (u,v)),
              'improved',sum(u[i]<v[i] for i in common))
