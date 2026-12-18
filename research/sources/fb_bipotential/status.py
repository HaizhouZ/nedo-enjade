import json,statistics
from pathlib import Path
r=[json.loads(l) for l in Path('train/train.jsonl').read_text().splitlines()]
j=max([0]+[i for i in range(1,len(r)) if r[i]['seconds']<=r[i-1]['seconds']])
r=r[j:]
print(r[-1])
print('session steps/s',round((r[-1]['step']-r[0]['step'])/max(.001,r[-1]['seconds']-r[0]['seconds']),1))
for s in sorted(set(x['source'] for x in r)):
    v=[100/(b['seconds']-a['seconds']) for a,b in zip(r,r[1:]) if a['source']==b['source']==s and b['step']-a['step']==100 and b['step']%600 and a['step']%600]
    if v: print(s,len(v),round(statistics.median(v),1))
print('peak logged GiB',max(x['memory_gib'] for x in r),'mean accepted',statistics.mean(x['accepted_fraction'] for x in r))
