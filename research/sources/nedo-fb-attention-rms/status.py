from pathlib import Path
import json,statistics,sys
names=['attention','attention_ring','../nedo-fb-learned-rms-500k','../nedo-fb-physical-time-500k']
def load(p):return json.loads(p.read_text())
def val(name,step):
    p=Path(name)/'run'/f'val_{step:06d}.json'
    if not p.exists():return
    a=load(p)
    return [{(r['family'],r['clip'],r['frame']):r['force_rms_N'] for r in a[k] if r.get('valid') and r['outer']==15} for k in ('records','warm_records')]
logs={name:[json.loads(v) for v in (Path(name)/'run/train.jsonl').read_text().splitlines(True) if v.endswith('\n')] for name in names}
cut=int(sys.argv[1]) if len(sys.argv)>1 else min(t[-1]['step'] for t in logs.values())
for name,rows in logs.items():
    prev=sec=bp=0
    for row in rows:
        if row['step']>cut:break
        diff=row['step']-prev;prev=row['step']
        sec+=diff/row['steps_per_s'];bp+=diff*row['backprop_fraction']
    print(name,'latest',rows[-1]['step'],'to',prev,round(prev/sec,2),'steps/s',round(100*bp/prev,2),'%')
for step in (10000,*range(50000,cut+1,50000)):
    if step>cut:break
    ref=val(names[2],step)
    for name in names:
        data=val(name,step)
        if not data:continue
        print(step,name,end=' ')
        for a,b in zip(data,ref):
            common=a.keys()&b.keys()
            print('N',round(statistics.median(a.values()),6) if a else None,'wins vs shared',sum(a[k]<b[k] for k in common),'/',len(common),end=' ')
        print()
