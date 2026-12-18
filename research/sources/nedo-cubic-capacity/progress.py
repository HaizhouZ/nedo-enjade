from pathlib import Path
import json, math,statistics
jobs=['w64d1','w96d1','w128d1','w96d2','w128d2','hard_w96d1']
if __name__=='__main__':
 for j in jobs:
  path=Path(j)/'run/train.jsonl'
  if not path.exists():continue
  records=[json.loads(l) for l in path.read_text().splitlines(keepends=True) if l.endswith('\n')]
  r=records[-1]
  recent=[r]
  for x in reversed(records[:-1]):
    if x['seconds']>recent[-1]['seconds'] or len(recent)>100:break
    recent.append(x)
  if len(recent)<2:continue
  speed=(r['step']-recent[-1]['step'])/(r['seconds']-recent[-1]['seconds'])
  print('%12s %6d  %5.1f/s   %.1f min   accepted %.2f    resets %d   median %.4g' % (j,r['step'],speed,(500000-r['step'])/speed/60,statistics.mean(x['accepted'] for x in recent),r['resets'],statistics.median(x['loss'] for x in recent if x['loss'] is not None)))
