"""Equal source counts for three complete training cycles. Reads live logs."""
from pathlib import Path
import math, json,csv,sys
from collections import defaultdict
D=Path(__file__).resolve().parent; root=D.parent
def rows(path):
    return [json.loads(x) for x in path.open() if x.endswith('\n')]
data=rows(root/'run/train.jsonl')
reg=rows(root.parent/'nedo-fb-natural-schur-soc-500k/run/train.jsonl')
pool={}
for ln in (root/'console.log').open():
    if ln.startswith('pool '):
        _,start,source,n,mem=ln.split()
        pool[int(start)]=(source,int(n))
def cycle(lower,upper):
    start=0
    result={}
    for x in data:
        j=x['step']
        if j>upper:break
        if start>=lower:
            source=x['source']
            block=(start-lower)//2400
            step0=lower+block*2400
            n=j-start
            hot=start!=step0
            assert 0<n<=100
            assert pool[step0][0]==source, (pool[step0],source,j)
            v=result.setdefault(source,dict(n=0,total=0,warm_t=0,warm_n=0,accepted=0,vertices=pool[step0][1]))
            dt=n/x['steps_per_s']
            v['n']+=n;v['total']+=dt;v['accepted']+=n*x['backprop_fraction']
            if hot:v['warm_t']+=dt;v['warm_n']+=n
        start=j
    return result
def grouped(c,keys):
    return {k:sum(v[k] for name,v in c.items() if name in keys) for k in next(iter(c.values()))}
def metrics(g):
    n,t=g['n'],g['total']
    return [n,round(t,4),round(n/t,2),round(100*g['accepted']/n,3),round(g['warm_n']/g['warm_t'],2) if g['warm_t'] else None]
now=data[-1]['step']
print('now',now)
if now<=259800:sys.exit()
r=[cycle(a,a+26400) for a in (22200,154200,259800)]
out=[]
for k in sorted(r[2]):
    if r[2][k]['n']<2400:continue
    assert all(row[k]['n']==2400 for row in r)
    rec=[k]
    for row in r:rec.extend([row[k]['vertices'],*metrics(row[k])])
    print(k,*(str(row[k]['vertices'])+'v '+str(metrics(row[k])[2]) for row in r))
    out.append(rec)
def write_table(filename):
    with (D/filename).open('w') as f:
        w=csv.writer(f)
        w.writerow(['family']+[period+'_'+field for period in ['initial','v1','v2'] for field in ['vertices','updates','seconds','updates_s','backprop_pct','updates_s_after_first_100']])
        w.writerows(out)
if now<286200:
    write_table('partial.csv')
    sys.exit()
assert all(len(row)==11 for row in r)
for label,cond in [('humans',lambda k:k.startswith('human')),('others',lambda k:not k.startswith('human')),('all',lambda k:True)]:
    rec=[label]
    for row in r:
        g=grouped(row,[k for k in row if cond(k)])
        rec.extend(['',*metrics(g)])
    print(rec)
    out.append(rec)
write_table('cycles.csv')
latest=r[-1]
all_ms=sum(z['total'] for z in latest.values())/26.4
val=[(p.stat().st_mtime-(root/'run'/('weights_'+p.stem[4:]+'.pt')).stat().st_mtime) for p in (root/'run').glob('val_*.json') if int(p.stem[4:])%50000==0]
avg=sum(val)/len(val)
total=prev=0
for x in reg:
    j=x['step']
    total+=max(0,j-max(now,prev))*latest[x['source']]['total']/2400
    prev=j
print('minutes to last validation', round((total+(10-now//50000)*avg)/60,1),'500k minutes',round((all_ms*500+avg*11)/60,1))
