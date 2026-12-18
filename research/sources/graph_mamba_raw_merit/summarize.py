import json,statistics as st
from pathlib import Path
import numpy as np
def med(x):return float(np.median(x)) if len(x) else None
def logged(root):
    rows=list(map(json.loads,(root/'train.jsonl').read_text().splitlines()))
    out={}
    for family in ['all',*dict.fromkeys(x['source']for x in rows)]:
        subset=[r for r in rows if family=='all' or r['source']==family]
        def avg(field):
            return np.average([x[field] for x in subset],weights=[1 if x['step']==1 else 99 if x['step']==100 else 100 for x in subset])
        speed=(subset[-1]['step']-subset[0]['step'])/(subset[-1]['timestamp']-subset[0]['timestamp']) if len(subset)>1 else None
        out[family]=dict(step=subset[-1]['step'],speed=speed,updates=sum(x['updates'] for x in subset),alpha=avg('alpha_mean'),damped=avg('short_frac')+avg('zero_frac'),zero=avg('zero_frac'),invalid_score=avg('invalid_score_frac'),terminal=avg('terminate_4x_frac'),maxmm=max(x['peak_mm']for x in subset))
    return out
def sphere(p):
    rows=json.loads(p.read_text());assert [r['frame']for r in rows]==list(range(605,1201,10))
    full=[r for r in rows if len(r['series'])==15]
    ab=[a for r in rows for a,b in r['coefficients']]
    end=[r['series'][-1][0] for r in full]
    return dict(n=len(full),better=sum(r['series'][0][0]>r['series'][14][0] for r in full),f1=med([r['series'][0][0]for r in rows if r['series']]),f5=med([r['series'][4][0]for r in rows if len(r['series'])>=5]),f15=med(end),p90=float(np.percentile(end,90)) if end else None,damped=sum(a<1 for a in ab)/len(ab) if ab else None,zero=ab.count(0.)/len(ab) if ab else None)
def val(p):
    r=json.loads(p.read_text())
    return {k:r[k] for k in ('complete','median_force_rms_N','warm_committed','warm_median_force_rms_N')}
def detail(key,d):
    out={k:round(v,5) if isinstance(v,float) else v for k,v in d.items()};print(key,out)
def summarize():
    result={}
    for tag in ('damped','raw'):
        root=Path('symlog/checks')/tag
        z=result[tag]={'train':logged(root)}
        detail(tag,z['train']['all'])
        for p in sorted((root/'live').glob('*.json')):
            a=z[p.stem]=sphere(p) if p.name.startswith('sphere') else val(p)
            detail(p.stem,a)
    Path('results.json').write_text(json.dumps(result,indent=2,allow_nan=False))
if __name__=='__main__':summarize()
