import json,copy
from pathlib import Path
for tag in ('fb','prox'):
 src=json.load(open('models/'+tag+'_rule.json'))
 out={'base':src}
 for idx,k in enumerate(src['terms']):
  a=copy.deepcopy(src)
  for w in a['weight'][0]:w[idx]=0.
  out['drop'+k]=a
 Path(f'prune/{tag}_drop.json').write_text(json.dumps(out))
