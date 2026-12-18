"""Per-window diagnostic of the readout and the state written to history."""
from pathlib import Path
from statistics import median
import math, json, csv
run=Path(__file__).parent/'run'
data=[json.loads(x) for x in (run/'train.jsonl').read_text().splitlines(keepends=True) if x.endswith('\n')]
groups={}
for r in data:
    groups.setdefault((r['step']-1)//5000,[]).append(r)
out=[]
for window,rows in groups.items():
    def peak(k):return max(x[k] for x in rows)
    def med(k):return median(x[k] for x in rows)
    err=max(abs(math.tanh(x['direction_max'])-x['history_max']) for x in rows)
    assert peak('history_max')<=1 and err<2e-6
    out.append(dict(end=rows[-1]['step'],logged=len(rows),max_direction=peak('direction_max'),max_history=peak('history_max'),
        write_error=err,median_direction_rms=med('direction_rms'),median_history_rms=med('history_rms'),
        median_frac_gt_099=med('history_frac_gt_099'),median_grad=med('grad_norm'),max_grad=peak('grad_norm'),
        median_max_scale_m=med('scale_max_m'),max_scale_m=peak('scale_max_m'),max_displacement_m=peak('displacement_max_m')))
with (run/'response.csv').open('w') as f:
    wr=csv.DictWriter(f,fieldnames=out[0].keys())
    wr.writeheader();wr.writerows(out)
print(out[-1])
