import json,statistics as st
from pathlib import Path
folder=Path('broadcast_checks/50000')
def get(arm,key):
 z=json.loads((folder/(arm+'.json')).read_text())
 return {(r['family'],r['clip'],r['frame']):r['force_rms_N'] for r in z[key] if r.get('outer')==15 and r['valid']}
for k in ['records','warm_records']:
 print(k)
 for model in ['full1','mean1','full2','mean2']:
  d=get(model,k)
  print(model,len(d),'median',st.median(d.values()),'support2',[(t[2],v) for t,v in d.items() if t[0]=='moving_support_2_layers'],'max',max(d.values()))
 for m,n in [('full1','full2'),('mean1','mean2'),('full1','mean1'),('full2','mean2')]:
  a,b=get(m,k),get(n,k)
  both=a.keys()&b.keys()
  print(n,'vs',m,len(both),sum(b[i]<a[i] for i in both),st.median((b[i]/a[i]-1)*100 for i in both))
