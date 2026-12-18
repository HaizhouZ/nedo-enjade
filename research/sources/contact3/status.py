import json,sys
from pathlib import Path
d=Path(sys.argv[1] if len(sys.argv)>1 else 'train500')
rows=[json.loads(s) for s in (d/'train.jsonl').read_text().splitlines()]
start=0
for i,(a,b) in enumerate(zip(rows,rows[1:]),1):
    if b['seconds']<=a['seconds'] or b['step']<=a['step']:start=i
rows=rows[start:]
for a in rows[-8:]:
    print(a['step'],a['source'],round(a['seconds'],2),a['backprop_fraction'],a['loss'],a['post_fb_rhs_rms_median'],round(a['grad_norm'],6),a['memory_gib'])
if len(rows)>2:
    start=rows[max(1,len(rows)-11)]
    print('recent steps/s',round((a['step']-start['step'])/(a['seconds']-start['seconds']),2))
    start=rows[0]
    print('segment steps/s since first log',round((a['step']-start['step'])/(a['seconds']-start['seconds']),2))
