"""Recompute paired statistics without GPU access from diagnosis/ and run logs."""
from pathlib import Path
from collections import Counter
import csv,json
import numpy as np
root=Path(__file__).resolve().parent
def table(path):
    with path.open() as f:return list(csv.DictReader(f))
def col(rows,key):return np.asarray([float(r[key]) for r in rows])
def md(x):return round(float(np.median(x)),8)
def summary(arm):
    print(arm)
    def read(tag):return table(root/'diagnosis'/f'{arm}_{tag}.csv')
    trace=read('trace')
    cross={(int(r['frame']),float(r['ga'])):r for r in read('cross')}
    direct=read('direct')
    boundary=read('boundary')
    training=read('training')
    logs=[json.loads(s) for s in (root/arm/'run/train.jsonl').read_text().splitlines() if s.strip().endswith('}')]
    for k in (6000,50000,400000,500000):
        path=root/arm/f'sphere/weights_{k:06d}.csv'
        if not path.exists():continue
        bench=table(path)
        fail={int(z['frame']):int(z['outer']) for z in bench if z['valid']=='False'}
        print('step',k,'first failure counts',sorted(Counter(fail.values()).items()))
        window=[r for r in logs if k-5000<int(r['step'])<=k and 'geometry_failure_fraction' in r]
        if window:print('mean rejected over 5k',len(window),round(float(col(window,'geometry_failure_fraction').mean()),6))
        curr=[z for z in trace if int(z['ck'])==k]
        if not curr:continue
        assert len(curr)==60
        for r in curr:
            stop=fail.get(int(r['frame']),16)
            assert bool(float(r['a_ok']))==(stop>1)
            if stop>1:assert bool(float(r['b_ok']))==(stop>2)
        ok=[z for z in curr if float(z['a_ok'])]
        for p in ('a_','b_'):
            g,raw,rmax,move,dad,gtd,contact,bulk=[col(ok,p+name) for name in 'g raw rawmax move dtad gtd precontact prebulk'.split()]
            assert (dad>0).all() and (gtd<0).all()
            print('paired',len(ok),p,'g_N contact_N bulk_N k_N/m gain_mm/N step_mm peak_mm limit_mm ratio',*[md(a) for a in (g,contact,bulk,dad/(13005*raw**2),1000*raw/g,1000*raw,1000*rmax,1000*rmax/move,-dad/gtd)])
        train=[z for z in training if int(z['step'])==k]
        rejected=[z for z in train if float(z['geometry'])]
        assert np.all(col(rejected,'gradnorm')==0)
        print('128 starts, 10 valid / geometry failures / Q shrink',sum(int(z['outer'])==10 and float(z['valid'])>0 for z in train),len(rejected),int(sum(col(rejected,'qrad')>0)))
        group=[r for r in direct if int(r['k'])==k]
        if group:
            a,b=col(group,'raw_avg'),col(group,'unit_avg')
            print('paired single updates, total / raw grow / unit grow / - to + / + to - / median fractional change',len(a),sum(a>0),sum(b>0),sum((a<0)&(b>0)),sum((a>0)&(b<0)),md(a),md(b))
    frames=sorted(f for (f,ga),r in cross.items() if ga==1 and float(r['a_ok']))
    late=[cross[f,1] for f in frames]
    early=[cross[f,-1] for f in frames]
    print('second passes at fixed late state',[(b,int(sum(col(late,'b_'+b+'_limit')<=1))) for b in ('late','early','reset','nod','nog','actual','bulk')])
    print('d ratio late/early',md(col(late,'b_late')/col(late,'b_early')))
    print('first total lower',sum(col(late,'a_total')<col(early,'a_total')),'shrink',sum(col(late,'a_rad')>0))
    paired=[f for f in frames if all(float(cross[f,t]['a_ok']) for t in (.99,1.01))]
    print('first derivative signs consistent',sum((float(cross[f,1.01]['a_total'])-float(cross[f,.99]['a_total']))*float(cross[f,1]['a_rad'])>0 for f in paired),'of',len(paired))
    for eta in (.1,.5,.9,1.1):
        rows=[r for r in boundary if float(r['eta'])==eta]
        assert len(rows)==sum(col(late,'b_late_limit')>1)
        print('boundary fraction, valid, gradient asks for shrink, n',eta,sum(col(rows,'valid')>0),sum(col(rows,'applied')>0),len(rows))
    fd={(int(z['frame']),float(z['eta'])):z for z in read('boundary_fd')}
    rows=[r for r in boundary if float(r['eta'])==.9]
    diff=[]
    for r in rows:
        lo,hi=[fd[int(r['frame']),u] for u in (.89,.91)]
        assert lo['valid']==hi['valid']=='1'
        diff.append((float(hi['total'])-float(lo['total']))/(float(hi['t'])-float(lo['t'])))
    d=np.asarray(diff)
    print('central differences: valid / shrink / sign agreement / median relative error',len(d),sum(d>0),sum(d*col(rows,'merit_dt')>0),md(abs(col(rows,'merit_dt')/d-1)))
    ray=read('ray')
    for t in (2,15):
        rows=[r for r in ray if r['kind']=='after1' and int(r['outer'])==t and float(r['ok'])]
        print('ray after first, t n force_RMS_N net_N',t,len(rows),md(col(rows,'force')),md(col(rows,'net')))
if __name__=='__main__':
    for arm in ('generic','physics'):summary(arm)
