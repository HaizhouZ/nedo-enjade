"""Reproducible summaries for the two repaired arms and their common baseline."""
from pathlib import Path
import csv,sys,os,json,statistics,time
from report import load,meta
import numpy as np
here=Path(__file__).resolve().parent
os.chdir(here)
baseline=Path('../nedo-fb-neural-b16/generic')
arms={'original':baseline,'unit':Path('unit'),'raw':Path('raw'),'absolute':Path('../nedo-fb-dual-abs-b16/absolute')}
schedule=[6000,*range(50000,500001,50000)]
def read_log(path):
    if not path.exists():return []
    by_step={}
    for line in path.read_text().splitlines(keepends=True):
        if not line.endswith('\n'):continue
        r=json.loads(line)
        by_step[r['step']]=r
    return list(by_step.values())
def sphere(path,k):
    src=path/'sphere'/f'weights_{k:06d}.csv'
    if not src.exists():return {}
    d={}
    for r in csv.DictReader(src.open()):
        assert float(r['max_init_error_m'])<1e-6
        r['valid']=r['valid']=='True'
        d.setdefault(int(r['frame']),{})[int(r['outer'])]=r
    if set(d)!=set(range(605,1201,10)) or any(max(v)<15 and v[max(v)]['valid'] for v in d.values()):return {}
    return d
def survival(d):
    return [next((j for j in sorted(v) if not v[j]['valid']),max(v)+1)-1 for v in d.values()]
def paired(x,y,t):
    assert set(x)==set(y)
    a,b=[{k for k in d if d[k].get(t,{}).get('valid')} for d in (x,y)]
    common=sorted(a&b)
    result=dict(total=len(x),baseline=len(a),current=len(b),common=len(common),lost=len(a-b),gained=len(b-a))
    for name in ('force_rms_N','soc_J','net_N','step_m'):
        if not common:break
        f,g=(np.asarray([float(z[j][t][name]) for j in common]) for z in (x,y))
        result[name]=dict(before=float(np.median(f)),after=float(np.median(g)),p90_before=float(np.percentile(f,90)),p90_after=float(np.percentile(g,90)),improved=int(np.sum(g<f)))
    return result
def analyze(ref,test,k):
    a,b=[load(path/'validation',k) for path in (ref,test)]
    if not a or not b:return
    for key in a:
        assert meta(a[key][min(a[key])])==meta(b[key][min(b[key])]),key
    x,y=[sphere(path,k) for path in (ref,test)]
    if not x or not y:return
    out=dict(step=k,reference=str(ref),arm=str(test),val={str(i):paired(a,b,i) for i in (1,5,15,50)},sphere={str(i):paired(x,y,i) for i in (1,5,15)})
    for name,s in [('original',x),('current',y)]:
        surv=survival(s)
        out[name]=dict(median_rounds=statistics.median(surv),pass2=sum(v>=2 for v in surv),geometry_fail=sum(v[max(v)]['geometry_failure']=='True' for v in s.values()))
    return out
def speed(rows):
    n=rows[-1]['step']
    ts=np.diff([0]+[r['step'] for r in rows])
    elapsed=sum(i/r['steps_per_s'] for i,r in zip(ts,rows))
    skip=sum(r['skipped_updates'] for r in rows)
    geo=sum(int(r.get('geometry_failed', round(i*16*r['geometry_failure_fraction']))) for i,r in zip(ts,rows))
    received=sum(r.get('reject_grad_nonzero',r.get('reject_seed_nonzero',0)) for r in rows)
    bp=sum(i*16*r['backprop_fraction'] for i,r in zip(ts,rows))
    return dict(n=n,seconds=round(elapsed,2),updates_per_sec=round((n-skip)/elapsed,2),skipped=skip,training_samples_per_sec=round(bp/elapsed,2),geometry_failure=round(geo/n/16,6),geom=geo,feedback=received,peak_gib=max(x['torch_peak_GiB'] for x in rows))
def snapshot():
    out={}
    for name,path in arms.items():
        rows=read_log(path/'run/train.jsonl')
        if not rows:continue
        r=rows[-1]
        recent=rows[-50:]
        def avg(k):return round(float(np.mean([z[k] for z in recent if z.get(k) is not None])),7) if any(z.get(k)!=None for z in recent) else None
        run=dict(**speed(rows),source=r['source'],last5k=dict(geometry=avg('geometry_failure_fraction'),feedback=avg('reject_feedback_fraction'),shrink=avg('reject_shrink_fraction'),grad=avg('grad_norm'),force=avg('force_rms_N_median')),readout_norm=r['readout_norm'],evaluations={})
        if name!='original':
            for k in schedule:
                if k>r['step']:break
                for refkey in ({'absolute':['original','raw'],'raw':['original','unit']}.get(name,['original'])):
                    label=f'{name}_vs_{refkey}_{k:06d}'
                    dst=Path('scores')/(label+'.json')
                    if dst.exists():item=json.loads(dst.read_text())
                    else:
                        item=analyze(arms[refkey],path,k)
                        if not item:continue
                        dst.parent.mkdir(exist_ok=True)
                        tmp=dst.with_suffix('.tmp'+str(os.getpid()))
                        tmp.write_text(json.dumps(item,indent=2,allow_nan=False))
                        tmp.replace(dst)
                    if refkey=='original':
                        run['evaluations'][k]=[item['val'][str(j)]['current'] for j in (15,50)]+[item['sphere'][str(j)]['current'] for j in (1,5,15)]+[item['current']['median_rounds']]
        out[name]=run
    return out
if __name__=='__main__':
    seen={}
    while True:
        out=snapshot()
        p=Path('summary.json')
        tmp=p.with_suffix('.tmp'+str(os.getpid()))
        tmp.write_text(json.dumps(out,indent=2,allow_nan=False))
        tmp.replace(p)
        for n,s in out.items():
            if n=='original':continue
            c=tuple(s['evaluations'])
            key=(s['n']//5000,c,s['skipped'])
            if key!=seen.get(n):
                print(n,s['n'],s['source'],s['updates_per_sec'],'skip',s['skipped'],'feedback',s['feedback'],'/',s['geom'],'last5k',s['last5k'],'val15/50 sphere1/5/15 survived',c[-1:] or None,s['evaluations'].get(c[-1]) if c else None,flush=True)
                seen[n]=key
        if '--follow' not in sys.argv or all(500000 in out.get(n,{}).get('evaluations',{}) for n in ('absolute','raw')):break
        time.sleep(20)
