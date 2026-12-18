import json
from pathlib import Path
a=json.load(open('fb_drop.json'))['base']
b=json.load(open('fb_test.json'))['b85g12n12']
assert a['terms']==b['terms']
p={}
for name,rule in [('16',a),('12',b)]:
 for s,ctrl in [('old',a),('refit',b)]:
  for v in ['same','new']:
   C=[r.copy() for r in ctrl['controller']]
   C[2]=a['controller'][2] if v=='same' else b['controller'][2]
   p[f'{name}{s}{v}']={**rule,'controller':C}
Path('fb_cross.json').write_text(json.dumps(p))
