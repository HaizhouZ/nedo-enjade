"""Run from the study directory. Report each fixed evaluation and exact train window."""
import json,math,statistics as st,csv,sys,time
from pathlib import Path as P
arms="delta native edit half both".split()
targets=[10000,50000,100000,250000,400000,450000,500000]
def value(x):return x is not None and math.isfinite(x)
def pct(xs,p=.5):
    x=sorted(t for t in xs if value(t))
    if not x:return math.nan
    i=p*(len(x)-1)
    return x[int(i)]*(1-i%1)+x[math.ceil(i)]*(i%1)
def terminal(root,k):
    trace=root/'sphere'/f'weights_{k:06d}.csv'
    if not trace.exists():return {}
    return {int(r['frame']):r for r in csv.DictReader(trace.open()) if r['outer']=='15' and r['valid']=='True'}
def train(path):
    with path.open() as f:
        rows={r['step']:r for r in (json.loads(line) for line in f if line.endswith('\n'))}
    data=[]
    prev=0
    for k,r in sorted(rows.items()):
        r['width']=k-prev
        prev=k
        data.append(r)
    return data
def agg(rows):
    n=sum(r['width'] for r in rows)
    if not n:return {}
    end=rows[-1]
    def avg(v):return sum(r['width']*r[v] for r in rows)/n
    def series(q):return [r[q] for r in rows if value(r[q])]
    def pre(k):return pct([v/8 for v in series('summed_param_grad_max')],k)
    return dict(through=end['step'],speed=n/sum(r['width']/r['steps_per_s'] for r in rows),accepted=avg('accepted_fraction'),backprop=avg('backprop_fraction'),
        geometries=sum(series('geometry_failed')),invalid=sum(series('invalid_scales')),outliers=sum(series('merit_gt_1e6')),skips=sum(series('skipped_updates')),
        clip=avg('clip_fraction'),clipmul=avg('clip_mean_factor'),dir=end['readout_norm'],scale=end['controller_norm'],net=end['parameter_norm'],min_log_s=min(series('log_scale_min'),default=math.nan),
        max_log_s=max(series('log_scale_max'),default=math.nan),max_direction=max(series('max_direction'),default=math.nan),
        preclip_grad_linf_sample_p50=pre(.5),preclip_grad_linf_sample_p99=pre(.99),preclip_grad_linf_sample_max=pre(1),merit_p50=pct(series('merit_median')),merit_max=max(series('merit_max'),default=math.nan))
def evaluate(arm,k):
    root=P('jobs')/arm
    result=dict(arm=arm,step=k)
    f=root/'checks'/f'{k:06d}.json'
    if f.exists():
        result.update(json.loads(f.read_text()))
        val=[r for s in ['','seed7421','seed2511'] for r in json.loads((root/'validation'/s/f.name).read_text())['records'] if r['valid'] and r['outer']==50]
        sphere=list(terminal(root,k).values())
        for name,rs in [('val',val),('sphere',sphere)]:
            for key in ['force_rms_N','net_N','soc_J']:
                for q in [50,90,100]:
                    result[f'{name}_{key}_{q}']=pct([float(v[key]) for v in rs],q/100)
    rot=root/f'rotation_{k}.json'
    if rot.exists():
        report=json.loads(rot.read_text())
        result.update(frames=sum(r['valid'] for r in report['records']),deg=report['records'][-1]['angle_deg'] if report['complete'] else None)
    p=root/'response'/f.name.replace('.json','.csv')
    if p.exists():
        warm=[r for r in csv.DictReader(p.open()) if int(r['t'])!=1]
        high=[r for r in warm if float(r['share'])>=.25]
        result.update(zeros=sum(float(v['fixed_um'])==0 for v in warm),joint_max_um=max(float(v['joint_max_um']) for v in warm),direct_um=pct([float(v['fixed_um']) for v in warm]),far_ratio=pct([float(r['remote_weak_um'])/float(r['weak_um']) for r in high if float(r['weak_um'])>0]),far_zeros=sum(float(r['weak_um'])==0 for r in high),nonfinite=sum(not math.isfinite(float(v['fixed_um'])) for v in warm))
    return result
def save(name,rows):
    f=P(name)
    with f.with_suffix('.tmp').open('w') as out:
        w=csv.DictWriter(out,fieldnames=list(dict.fromkeys(k for row in rows for k in row)));w.writeheader();w.writerows(rows)
    f.with_suffix('.tmp').replace(f)
if __name__=='__main__':
    vals=[]; windows=[]
    print('arm step avg/s accepted% invalid skips >1MJ dir scale net max|dir| logSmin..max [last check: holdout sphere p50/N]')
    for arm in arms:
        root=P('jobs')/arm
        path=root/'run/train.jsonl'
        if not path.is_file() or not path.stat().st_size:continue
        rows=train(path)
        a=agg(rows)
        if not a:continue
        ks=[k for k in targets if k<=a['through']]
        for k in ks:vals.append(evaluate(arm,k))
        v=next((x for x in reversed(vals) if x['arm']==arm and 'complete_50' in x),{})
        msg='' if not v else '{step}: {complete_50} {complete_15_sphere} {sphere_force_rms_N_50:.4g}'.format(**v)
        print(arm,'{through} {speed:.1f} {accept:.2f} {invalid} {skips} {outliers} {dir:.3g} {scale:.3g} {net:.3g} {max_direction:.3g} {min_log_s:.1f}..{max_log_s:.1f}'.format(**a,accept=a['accepted']*100),msg)
        windows.append(dict(arm=arm,start=1,window='all',**a))
        lo=0
        for k in sorted(set(ks+[a['through']])):
            windows.append(dict(arm=arm,start=lo+1,window='segment',**agg([r for r in rows if lo<r['step']<=k])))
            lo=k
    save('evaluation.csv',vals);save('training_windows.csv',windows)
