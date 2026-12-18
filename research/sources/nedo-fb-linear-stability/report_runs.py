"""Summarize training and diagnostic runs and preserve failed trials."""
from results import *
import collections
def rotation(a,k):
    p=P('jobs')/a
    paths=[p/f'rotation_{k}.json',*sorted((p/'screen').glob(f'{k:06d}-*.json')),*sorted((p/'repeats').glob(f'{k}-*.json'))]
    ret=[]
    for f in paths:
        if not f.exists():continue
        report=json.loads(f.read_text())
        assert report['protocol']['arm']==a and report['step']==k and report['frames_requested']==600
        valid=[r for r in report['records'] if r['valid']]
        end=report['records'][-1]
        assert report['complete']==(len(valid)==600)
        ret.append(dict(arm=a,step=k,source=str(f),completed=len(valid),angle=end['angle_deg'] if report['complete'] else None,
              failure=None if report['complete'] else ('geometry' if end.get('geometry_failure') else end.get('error') or end.get('status')),
              failed_outer=None if report['complete'] else end['outer'],
              **{f'{key}_p{q}':pct([r[key] for r in valid],q/100) for key in ['force_rms_N','net_N','soc_J'] for q in [50,90]}))
    return ret
def memory(a,k):
    p=P('jobs')/a/'memory'/f'weights_{k:06d}.csv'
    if not p.exists():return None
    rs=list(csv.DictReader(p.open()))
    if not rs:return None
    return dict(arm=a,step=k,n=len(rs),direction_low=sum(float(r['direction_slope'])<.02 for r in rs),ctrl_low=sum(float(r['ctrl_min_slope'])<1e-4 for r in rs),
        **{f'{key}_p{q}':pct([float(r[key]) for r in rs],q/100) for key in list(rs[0])[2:] for q in [50,90,100]})
if __name__=='__main__':
    allarms=arms+['control','decay','clip','norm','combined','forget','joint','penalty']
    long=[];sensitivity=[];val=[]
    for a in allarms:
        for k in sorted(set(targets+[30000])):
            long.extend(rotation(a,k))
            m=memory(a,k)
            if m:sensitivity.append(m)
            if (P('jobs')/a/'checks'/f'{k:06d}.json').exists():val.append(evaluate(a,k))
    save('all_fixed.csv',val);save('all_long.csv',long);save('all_memory.csv',sensitivity)
    for a in arms:
        runs=[r for r in long if r['arm']==a]
        print(a,[(r['step'],r['completed'],round(r['angle'],1) if r['angle'] is not None else '-') for r in runs[-4:]])
