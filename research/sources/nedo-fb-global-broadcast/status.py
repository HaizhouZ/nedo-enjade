"""Read only completed log lines and compare the common training prefix."""
from pathlib import Path
import json,statistics as st
root=Path(__file__).resolve().parent
new=root/'global_broadcast'/'run'
base=root.parent/'nedo-fb-global-message'/'global_message'/'run'
def logs(d):
    return [json.loads(l) for l in (d/'train.jsonl').read_text().splitlines(True) if l.endswith('\n')]
a,b=logs(new),logs(base)
limit=min(a[-1]['step'],b[-1]['step'])
for label,rows in [('global_broadcast',a),('spatial',b)]:
    prev=sec=bp=0
    for row in rows:
        if row['step']>limit:break
        count=row['step']-prev
        prev=row['step']
        sec+=count/row['steps_per_s']
        bp+=count*row['backprop_fraction']
    print(label,'latest',rows[-1]['step'],'common step',prev,'updates/s',round(prev/sec,2),'backprop %',round(bp/prev*100,2))
print('recent log medians', {key:round(st.median(r[key] for r in a[-50:] if key in r),6) for key in ['global_to_local_norm','global_state_rms','global_out_grad','value_grad']})
for p in sorted(new.glob("val_*.json")):
    if not (base/p.name).exists():continue
    ref=json.loads((base/p.name).read_text())
    run=json.loads(p.read_text())
    for key in ['records','warm_records']:
        def get(d):return {(r['family'],r['clip'],r['frame']):r['force_rms_N'] for r in d[key] if r.get('valid') and r['outer']==15}
        u,v=get(run),get(ref)
        shared=u.keys()&v.keys()
        if shared:print(run['step'],key,'force medians new,old',*(round(st.median(t[i] for i in shared),6) for t in (u,v)),'improved',sum(u[i]<v[i] for i in shared),'/',len(shared))
