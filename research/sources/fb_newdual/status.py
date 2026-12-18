from pathlib import Path
import json,numpy as np
a=[json.loads(s) for s in Path('train/train.jsonl').read_text().splitlines() if s.endswith('}')]
b=a[-1]
print('step',b['step'],'mean rate',b['step']/b['seconds'],'sources',len(set(z['source'] for z in a)))
for k in ('accepted_fraction','descent_fraction','history_correction_rms','grad_norm','memory_gib'):
 print(k,'mean, min, max',np.round([np.mean([z[k] for z in a]),min(z[k] for z in a),max(z[k] for z in a)],5))
