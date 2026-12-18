import json,sys,collections
from pathlib import Path
for arm in sys.argv[1:]:
 rows=[json.loads(l) for l in Path(arm,'run/train.jsonl').read_text().splitlines() if l.endswith('}') and json.loads(l)['step']<=6000]
 data=collections.defaultdict(list)
 prev=0
 for r in rows:
    n=r['step']-prev;prev=r['step']
    r.update(n=n,dt=n/r['steps_per_s'],actual=n-r['skipped_updates'])
    for k in ['all',r['source']]:
        data[k].append(r)
 print(arm,'full including initialization of each new bucket. warm excludes first log after rotation/compile.')
 for k,b in data.items():
    dt=sum(r['dt'] for r in b)
    a=sum(r['actual'] for r in b)
    hot=[r for r in b if r['step']>100 and r['rotate_ms']==0]
    valid=sum(r['n']*r['backprop_fraction']*16 for r in b)
    print(k,'steps',a,'sec',round(dt,2),'steps/s',round(a/dt,2),'warm',round(sum(r['actual'] for r in hot)/sum(r['dt'] for r in hot),2) if hot else 0,'valid samples/s',round(valid/dt,1),'replay sec',round(sum(r['n']*r['synchronized_replay_ms']/1000 for r in b),2),'rotate sec',round(sum(r['n']*r['rotate_ms']/1000 for r in b),2))
