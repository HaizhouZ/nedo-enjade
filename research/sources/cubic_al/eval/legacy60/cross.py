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
  t=pd.DataFrame(dict(K=q['K'],KC=q['K']*q['C'],gap=q['g']*1e6,good=good,raw=-q["p"]*1e6),index=z['key'+str(j)])
  series.append(t)
 for i in (5,):
  common=series[i-1].index
  for t in series[i-1:]:common=common.intersection(t.index)
  u=[t.loc[common] for t in series[i-1:]]
  good=np.logical_and.reduce([t.good.values for t in u])
  g=np.stack([t.gap.values for t in u])
  p=np.stack([t.raw.values for t in u])
  def changes(x):
   bits=np.where(x>1,1,np.where(x<-1,-1,0))
   for x,y in zip(bits,bits[1:]):y[y==0]=x[y==0]
   return ((bits[1:]*bits[:-1])<0).sum(0)
  a=changes(g);b=changes(p)
  rows.append(pd.DataFrame(dict(frame=f,changes=a[good],rawchanges=b[good],positive=(g[:,good]>1).any(0),rawpos=(p[:,good]>1).any(0),g5=g[0,good],g15=g[-1,good],u0=u[0].KC[good],u1=u[-1].KC[good])))
  if f==805:
   print('805',np.median(g[:,good],1),g[:,good][:,:3].round(2))
r=pd.concat(rows);r.to_csv(d/'cross.csv')
print(r.describe().round(2).to_string());print('cross',sum(r.changes>0),sum(r.rawchanges>0),r.positive.sum(),r.rawpos.sum(),len(r))
