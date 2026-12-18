"""Summarize the saved records on CPU. No training or inference."""
import csv,json,hashlib
from pathlib import Path
import numpy as np
d=Path(__file__).resolve().parent
arms=['base','stable','inward']
assert len({hashlib.sha256((d/a/'starts.jsonl').read_bytes()).digest() for a in arms})==1
rows=json.loads((d/'first.json').read_text())
window=json.loads((d/'window.json').read_text())
def write(name,keys,items):
    with (d/name).open('w',newline='') as f:
        w=csv.writer(f);w.writerow(keys.split());w.writerows(items)
def ok(seq):
    return len(seq)==15 and seq[-1]['valid']
def q(x):
    return list(np.percentile(x,[50,90,100]))
def index(a):
    return {(r['step'],r['family']):r for r in rows if r['arm']==a}
def warm(a):
    return {k:v['warm'][-1]['force'] for k,v in index(a).items() if ok(v['warm'])}
results=[];pairs=[]
for a in arms:
    rr=index(a);assert len(rr)==72
    log=[json.loads(t) for t in (d/a/'train.jsonl').read_text().splitlines()]
    ds=np.diff([150000]+[t['step'] for t in log])
    assert ds.sum()==6600 and min(ds)>0
    speed=ds.sum()/sum(n/t['steps_per_s'] for n,t in zip(ds,log))
    g=[t['grad_norm'] for t in log]
    w=warm(a)
    results.append([a,speed,*np.percentile(g,[50,95,100]),sum(ok(t['cold']) for t in rr.values()),len(w),*q(list(w.values()))])
    if a!='base':
        b=warm('base')
        ids=sorted(b.keys() & w.keys())
        pairs.append([a,len(ids),sum(w[k]<b[k] for k in ids),*q([b[k] for k in ids]),*q([w[k] for k in ids])])
write('metrics.csv','arm updates_s grad_med grad_p95 grad_max cold_72 warm_72 warm_med_N warm_p90_N warm_max_N',results)
write('paired.csv','variant common_warm lower_than_base base_med_N base_p90_N base_max_N variant_med_N variant_p90_N variant_max_N',pairs)
summ=[]
for a in ['seed',*arms]:
    rr=[t for t in window if t['arm']==a]
    fs=[s['steps'][-1]['force'] for r in rr for s in r['frames'] if s['commit']]
    summ.append([a,len(rr),sum(r['commits']==r['available'] for r in rr),sum(r['available'] for r in rr),len(fs),*q(fs)])
write('window_summary.csv','arm windows complete_windows frames committed completed_med_N completed_p90_N completed_max_N',summ)
write('window.csv','arm family clip frame attempted committed final_outer trial_rms_N',([r['arm'],r['family'],r['clip'],r['frames'][0]['frame']+i,int(i<len(r['frames'])),int(s['commit']),s['steps'][-1]['outer'],s['steps'][-1].get('force')] if s else [r['arm'],r['family'],r['clip'],r['frames'][0]['frame']+i,0,0,None,None] for r in window for i in range(r['available']) for s in [r['frames'][i] if i<len(r['frames']) else None]))
