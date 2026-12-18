import json,statistics as st
from pathlib import Path
r=[*map(json.loads,open('online/metrics.jsonl'))]
if Path('online/fixed47/final-row.json').exists():r.append(json.load(open('online/fixed47/final-row.json')))
for k in ('hz','dt_ms','young','gap','fb_scale','friction','compliant_fraction'):
 print(k,min(x['physics/'+k+'_min'] for x in r),max(x['physics/'+k+'_max'] for x in r))
print('invalid',sum(x['rollout/invalid'] for x in r),sum(x['train/batch_size'] for x in r))
print('updates: ',sum(x['train/updated'] for x in r),'warm:',st.median(x['train/end_to_end_updates_s'] for x in r))
