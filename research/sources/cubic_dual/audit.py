import json, numpy as np
from pathlib import Path
r=[json.loads(l) for l in open('run/train.jsonl')]
assert [a['step'] for a in r]==[1,*range(100,500001,100)]
elapsed=sum(x['seconds'] for x in r if x['step'] in [430000,500000])
spent=json.loads(Path('first_train.jsonl').read_text().splitlines()[-1])['seconds']+r[-1]['seconds']
print('seconds, rate, incl dropped steps',elapsed,500000/elapsed,spent,500000/spent)
for a in [r[1:],r[-500:]]:
 print('training gaps',np.percentile([v['anchor_trial_max_m'] for v in a],[50,90,99,100]),'refresh',sum(v['refreshed'] for v in a)/sum(v['projected'] for v in a))
a=[json.loads(l) for l in open('eval/coverage.jsonl')]
for s in [a,[x for x in a if x['step']>450000]]:
 print('coverage',len(s),sum(x['affected']>0 for x in s),sum(x['diff_rms']>1e-5 for x in s),np.percentile([x['diff_rms'] for x in s],[50,90,99,100]),sum(x['affected'] for x in s),sum(x['vertices'] for x in s))
