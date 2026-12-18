import numpy as np,pandas as pd,sys
from pathlib import Path
root=Path(__file__).resolve().parent
rows=[]
for t in sys.argv[1:]:
 a=np.load(root/f'angles_{t}.npz')
 x=dict(zip(a['modes'],a['matrix'].transpose(1,0,2).astype(float)))
 j=np.tile(np.arange(1,16),60)
 assert np.isfinite(x['base']).all()
 for tag in ['move','real','prior','shuffle','local','localold','localshuffle']:
  v=x[tag+'pos']-x[tag+'neg']
  for phase,s in [('all',j>1),('early',(j>1)&(j<=5)),('late',j>5)]:
   y=v[s]
   rows.append([t,tag,phase,*np.median(y[:,1:5],axis=0),np.percentile(abs(y[:,5]),99),np.max(x[tag+'pos'][s,6]),100*np.median(np.expm1(y[:,0])),100*np.mean(y[:,0]<0),np.median(np.abs(np.expm1(y[:,0])))*100])
d=pd.DataFrame(rows,columns='ck target phase d_gd d_gp d_g_dx d_z d_norm max_node_difference median_gain_pct pct_smaller abs_pct'.split())
print(d[d.phase=='all'].round(4).to_string(index=False));d.to_csv(root/'response.csv',index=False)
