"""Same valid index sets for activation and parameter-gradient comparisons."""
from pathlib import Path
import csv, json
import numpy as np
r=Path('corrected')
def grad(k):
    with (r/'gradients'/f'{k}.csv').open() as f:
        return {(x['frame'],x['t']):x for x in csv.DictReader(f) if x['valid']=='1.0'}
tags=('old','bounded','500000')
values={k:grad(k) for k in tags}
common=set.intersection(*(set(x) for x in values.values()))
out={}
for k,d in values.items():
    measures={}
    for group,keys in [('valid',set(d)),('matched',common)]:
        measures[group]=dict(n=len(keys),small_direction=sum(float(d[t]['peak_slope'])<.02 for t in keys),
            small_scale=sum(float(d[t]['scale_grad'])<1e-4 for t in keys),
            dir_weight_grad_median=np.median([float(d[t]['dir_weight']) for t in keys]))
    with (r/'response'/f'{k}.csv').open() as f:
        q=[x for x in csv.DictReader(f) if x['t']!='1']
    rare=[x for x in q if float(x['share'])>=.25]
    assert len(q)==360 and len(rare)==53 and min(float(x['weak_um']) for x in rare)>0
    measures['probes']=dict(n=len(q),no_response=sum(float(x['fixed_um'])==0 for x in q),
        fixed_median_um=np.median([float(x['fixed_um']) for x in q]),retention_n=len(rare),
        remote_retention=np.median([float(x['remote_weak_um'])/float(x['weak_um']) for x in rare]),
        negative_direction=sum(float(x['signed_um'])<0 for x in q))
    out[k]=measures
    print(k,measures)
(r/'paired.json').write_text(json.dumps(out,indent=2))
