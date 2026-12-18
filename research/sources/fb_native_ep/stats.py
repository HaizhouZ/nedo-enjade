import numpy as np,json
from pathlib import Path
for name in ['native','literal','projected']:
 f=Path(name)/'train.jsonl'
 if not f.exists():continue
 rows=[json.loads(l) for l in open(f) if '"seconds"' in l]
 if not rows:continue
 last=rows[-1];hot=[100/(b['seconds']-a['seconds']) for a,b in zip(rows,rows[1:]) if b['step']%600 not in [0,100] and b['step']>100]
 print(name,last['step'],round(last['step']/last['seconds'],1),'median hot',round(np.median(hot),1),'valid',np.mean([x['accepted_fraction'] for x in rows[1:]]),'descent',np.mean([x['descent_fraction'] for x in rows[1:]]),'peak',max(x['memory_gib'] for x in rows))
