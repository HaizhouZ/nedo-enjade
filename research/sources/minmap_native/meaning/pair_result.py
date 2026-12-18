from pathlib import Path
import numpy as np,pandas as pd,sys
root=Path(__file__).resolve().parent
rows=[]
for pop in sys.argv[1:]:
 a=np.load(root/f'pair_{pop}.npz')
 x=dict(zip(a['modes'],a['matrix'].transpose(1,0,2)))
 n=len(a['nets'])
 for k in ['all','strong','weak','neutral','local_neutral']:
  ids=np.tile(np.arange(1,16),60)
  for step,take in [('total',ids>1),('early',(ids>1)&(ids<6)),('late',ids>5)]:
   d=(x[k+'+']-x[k+'-'])[take]
   for i,who in enumerate(a['nets']):
    v=d[:,i]
    rows.append([pop,who,k,step,len(v),sum(v<0),100*np.median(np.expm1(v)),100*np.median(abs(np.expm1(v))),*np.median(d[:,n:n+5],axis=0),np.max(abs(d[:,n+1])),np.max(abs(d[:,n+2])),np.max(x[k+'+'][take,n+5]),np.max(abs(d[:,n+6]))])
r=pd.DataFrame(rows,columns='source who action stage n smaller median_pct abs_pct gd gp g_dx mean_gd mean_gp max_gp max_g_dx max_norm max_z'.split())
print(r[r.stage=='total'].round(6).to_string(index=False));r.to_csv(root/'paired_angles.csv',index=False)
