import json,collections,statistics as st,os
from pathlib import Path
a=list(map(json.loads,open('online/metrics.jsonl')))
if Path('online/fixed47/final-row.json').exists():a.append(json.load(open('online/fixed47/final-row.json')))
if a:
 print(a[-1]['step'],set(r['physics/hz'] for r in a),a[-1]['sampling/motions_seen'],a[-1]['train/wall_updates_s'],max(r['gpu/device_used_gib'] for r in a))
 for x in ['rollout/invalid','train/final_force_rms','train/fb_force_decrease_fraction','train/curvature_loss','train/updated']:
  print(x,st.mean(r.get(x,0) for r in a[:40]),st.mean(r.get(x,0) for r in a[-40:]))
 print('by family',collections.Counter(r['source'] for r in a))
 print('warm',sum(r['train/updated'] for r in a[120:])/max(.001,sum(r['timing/correction_s']+r['timing/sampling_s'] for r in a[120:])))
print('proposals',collections.Counter(r.get('hz') for r in map(json.loads,open('online/proposals.jsonl'))))
