from pathlib import Path
import numpy as np, json, csv
current=Path('run')
ref=Path('../graph_mamba_soc_curvature/run')
def report(folder,k):
    r=[json.loads(l) for l in (folder/'train.jsonl').read_text().splitlines(True) if l.endswith('\n')]
    r=[x for x in r if x['step']%100==0 and x['step']<=k]
    assert [x['step'] for x in r]==list(range(100,k+1,100))
    g=np.array([x['grad_norm'] for x in r])
    val=json.loads((folder/f'val_{k:06d}.json').read_text())
    starts={x['family']:(x['clip'],x['frame']) for x in val['records'] if x.get('outer')==1}
    wk=[x for x in val['warm_records'] if x.get('outer')==15 and x['valid']]
    force=[x['force_rms_N'] for x in wk]
    failed=folder/'rotation'/f'{k}_failure.json'
    return starts,dict(step=k,method=folder.resolve().parent.name,grad_median=np.median(g),grad_p99=np.quantile(g,.99),grad_ratio=np.quantile(g,.99)/np.median(g),first=val['complete'],committed=val['warm_committed'],median_N=val['median_force_rms_N'],warm_median_N=val['warm_median_force_rms_N'],warm_worst_N=max(force,default=None),failed_frame=json.loads(failed.read_text())['frame'] if failed.exists() else None)
out=[]
for k in (10000,20000,30000,50000,100000):
    if not (current/f'val_{k:06d}.json').exists():continue
    a,b=[report(d,k) for d in [ref,current]]
    assert a[0]==b[0] and len(a[0])==9
    out.extend([a[1],b[1]])
with (current/'matched_report.csv').open('w') as fp:
    writer=csv.DictWriter(fp,fieldnames=out[0].keys());writer.writeheader();writer.writerows(out)
