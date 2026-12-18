from pathlib import Path
import json,statistics as st
def load(p,k):
 return {(r['src'],r['path'],r['frame']):r['curve'] for r in json.load(open(p+'/panel.json')) if r['model']==k}
ds=[load('eval320000',k) for k in ['frozen','tail']]+[load('../fb_chain/eval500','frozen')]
if Path('eval500000/panel.json').exists():ds.extend(load('eval500000',k) for k in ['frozen','tail'])
for d in ds:
 assert d.keys()==ds[0].keys() and len(d)==27
 print('max init diff',max(abs(d[k][0]-ds[0][k][0]) for k in d))
 for k,c in d.items():
  assert len(c)==201 and all(x!=None for x in c)
  a,b,e=[st.median(c[j:j+50]) for j in [51,101,151]]
  if k[0]=='human_vto' or e>=.01:print(k[0],k[2],'%0.3g %0.3g %0.3g %+.1f%%'%(a,b,e,100*(e/b-1)))
 print('high',sum(st.median(c[151:])>=.01 for c in d.values()))
