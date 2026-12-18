from pathlib import Path
import os
import pandas as pd
import numpy as np
os.chdir(Path(__file__).resolve().parent)
def gnn(n,e):
 # float32, count each input read + output write per op, excluding tiny outputs
 w=96
 main=dict(encode=4*n*(9+5*w),norm=4*n*(6*w),
    neighbor=e*(4*w+8)+16*n+4*w*n,
    graph_project=4*n*2*w,skip=4*n*6*w,
    ffn=4*n*(5*w+8*w+5*w),dir=4*n*(5*w+3+6),pool=4*n*w,
    weights=4*(9*w+w*w+w*w+8*w*w+2*(w*w+w*3)))
 return main
def pcg(r,k):
 n,b,E,S=r.nodes,r.blocks,r.entries,r.packed
 assert E==r.cached and n==r.active
 # 3 scalar rows per block. Each row fetches 3 scalars of the vector per column.
 # workspace_exchange written once per dof per action, including the history initialization.
 # sums: 4+2 in forwarding, 1+3 per further iteration
 return dict(matrix=8*E+24*S+36*(E-S),vector_read=36*(E+n)*k,exchange_write=12*n*k,
   reduction=4*b*(1+b)*(4*k+2),setup_io=4*n*(18+6+12+6+6))
rows=[];times=[]
for name in ('pressFBpcg','pressMpcg','sphereMpcg'):
 d=pd.read_csv(name+'_traffic.csv')
 assert (d.cached==d.entries).all() and (d.active==d.nodes).all()
 assert len(d[d.outer==15])==60
 r=d[d.outer==15].median()
 assert r["unique"]*2==r.entries
 n,e=(13005,76000) if name.startswith('sphere') else (2500,14208)
 print(name, r.entries, r.packed, 'dedup coeff/metadata/diag MB',((36*r.entries-12*r.packed)/2+8*r.entries+72*r.nodes)*1e-6,'exchange kB',12*r.nodes/1000)
 for tag,data in [('NeDO',gnn(n,e))]+[(str(k),pcg(r,k)) for k in (10,20,50,100)]:
  rows.append(dict(scene=name,method=tag,MB=sum(data.values())*1e-6,**{k:v*1e-6 for k,v in data.items()}))
for job in ('FBpcg','FB','Mpcg','M'):
 t=pd.read_csv('press'+job+'_times.csv')
 x=t.groupby('i').mean()
 s=pd.read_csv('../press/strong_'+job+'_check.csv')
 for j in [15,30,40,50]:
  z=s[s.j==j]
  times.append(dict(method=job,outer=j,ms=x[str(j)].median(),p90_ms=x[str(j)].quantile(.90),hard_limit_um=z.violation.median(),residual_mN=z.R_mN.median()))
df=pd.DataFrame(rows)
df.to_csv('traffic.csv',index=False)
print(df.fillna(0).round(2).iloc[[0,1,2,3,4,10,11,12,13,14]].to_string(index=False))
t=pd.DataFrame(times)
t.to_csv('press_timing.csv',index=False)
print(t[t.outer.isin((15,50))].round(2).to_string(index=False))
