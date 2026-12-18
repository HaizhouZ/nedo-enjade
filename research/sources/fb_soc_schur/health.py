import json,statistics,math
from pathlib import Path
r=[json.loads(s) for s in Path('train/train.jsonl').read_text().splitlines()]
for a in range(0,r[-1]['step'],600 if r[-1]['step']<12000 else 2400):
 z=[x for x in r if a<x['step']<=a+(600 if r[-1]['step']<12000 else 2400)]
 if z:
  print(z[-1]['step'],z[-1]['source'],*[str(round(f([x[k] for x in z]),5)) for f,k in [(statistics.mean,'accepted_fraction'),(statistics.median,'loss'),(max,'loss'),(statistics.median,'post_fb_rhs_rms_median')]])
print('nonfinite or no gradient',sum(not math.isfinite(x['loss']) or not x['backprop_samples'] or not math.isfinite(x['grad_norm']) for x in r))
