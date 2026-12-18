import json,sys,numpy as np
from collections import defaultdict
for path in sys.argv[1:]:
 d=defaultdict(list);keep=defaultdict(int)
 for ln in open(path):
  if ln.startswith('compare'):print(ln.strip())
  if ln.startswith('{'):
   z=json.loads(ln);k=z['family'],z['key'];d[k]+=z['ms'][1:];keep[k]+=z['valid']
 for k,v in d.items(): print(*k,keep[k],len(v),np.round(np.percentile(v,[5,15,35,50,80]),3),round(np.mean(v),3))
