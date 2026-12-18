from pathlib import Path
import numpy as np,pandas as pd
d=Path(__file__).resolve().parent
exec((d/'fbwhy.py').read_text().split('for f in range(605')[0])
rows=[]
for f in range(605,1200,10):
 z=np.load(d/'fbtrace15'/f'{f}.npz')
 w,inv=float(z['width']),float(z['inv'])
 series=[]
 for j in range(1,16):
  q=calc(z['v'+str(j)].astype('d'))
  good=(q['L']>1e-6)&(q['K']>1e-4)&q['soft']&(q['E']==1.)
  t=pd.DataFrame(dict(K=q['K'],KC=q['K']*q['C'],gap=q['g']*1e6,good=good),index=z['key'+str(j)])
  series.append(t)
 for i in (1,3,5,10):
  common=series[i-1].index
  for t in series[i-1:]:common=common.intersection(t.index)
  u=[t.loc[common] for t in series[i-1:]]
  good=np.logical_and.reduce([t.good.values for t in u])
  g=np.stack([t.gap.values for t in u])
  for tol in [0.,-1.]:
   m=good&(g.max(0)<tol)
   a,b=u[0][m],u[-1][m]
   rows.append(dict(frame=f,start=i,tol=tol,count=m.sum(),base=good.sum(),cross=(good&(g.min(0)<-1)&(g.max(0)>1)).sum(),g1=a.gap.median(),g2=b.gap.median(),k1=a.K.median(),k2=b.K.median(),kc1=a.KC.median(),kc2=b.KC.median(),grow=(b.K>a.K).mean()))
out=pd.DataFrame(rows)
out.to_csv(d/'oneside.csv',index=False)
print(out.groupby(['start','tol']).median().round(3).to_string())
print(out.groupby(['start','tol'])[['count','base','cross']].sum())
