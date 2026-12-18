"""Report comparable intervals, not snapshots of fast batches."""
import json,statistics,sys
from pathlib import Path
p=Path(__file__).resolve().parent
def metrics(path,s0):
    prev=s0
    result={}
    for line in path.read_text().splitlines(keepends=True):
        if not line.endswith('\n'):continue
        row=json.loads(line)
        if row['step']<=s0:continue
        m=row['step']-prev
        keys=[row['source'],'combined']
        for k in keys:
            f=result.setdefault(k,dict(updates=0,sec=0,valid=0,reduction=0,grad=[],merit=[],p90=[]))
            f['updates']+=m
            f['sec']+=m/row['steps_per_s']
            f['valid']+=m*row['accepted_fraction']
            f['reduction']+=m*row['descent_fraction']
            f['grad'].append(row['grad_norm'])
            f['merit'].append(abs(row['merit']))
            if row['post_fb_rhs_rms_p90'] is not None:f['p90'].append(row['post_fb_rhs_rms_p90'])
        prev=row['step']
    for k,r in result.items():
        n=r['updates']
        print(f"{k:27}  {n:6}  {n/r['sec']:6.1f} steps/s   valid {100*r['valid']/n:6.2f}%   desc {100*r['reduction']/n:6.2f}%   grad max {max(r['grad']):8.3g}  |merit| max {max(r['merit']):9.3g}   RHS p90 med {statistics.median(r['p90'] or [float('nan')]):8.3g}")
if __name__=='__main__':metrics(p/'run/train.jsonl',10000)
