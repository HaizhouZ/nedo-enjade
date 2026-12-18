from pathlib import Path
import numpy as np,pandas as pd
d=Path(__file__).resolve().parent
f,c=[np.vstack([np.load(d/f'over_{net}{net}{net}_{law}.npy').reshape(-1,11) for net in 'FC']) for law in 'FC']
def bracket(x):
 return (x[:,2]<0)&(x[:,6]<0)&(np.diff(x[:,6:10],axis=1)>0).all(1)
mask=bracket(f)&bracket(c)
rows=[]
for k,v in [('accepted',mask),('not_matched',~mask),('all',np.ones(len(mask),dtype=bool))]:
 for net,z in [('F',np.arange(len(mask))<2400),('C',np.arange(len(mask))>=2400),('pooled',np.ones(len(mask),dtype=bool))]:
  m=v&z; a=f[m,5]>0;b=c[m,5]>0
  rows.append([k,net,m.sum(),(a&~b).sum(),(b&~a).sum(),(a&b).sum(),(~a&~b).sum(),a.mean(),b.mean()])
u=pd.DataFrame(rows,columns='condition trajectory n FB_only C_only both neither FB_rate C_rate'.split())
print(u.round(3).to_string(index=False));u.to_csv(d/'crossings.csv',index=False)
print('differences in restored signs',sum((f[:,9]>0)!=(f[:,5]>0))+sum((c[:,9]>0)!=(c[:,5]>0)))
x=pd.read_csv(d/'damped15.csv')
print(x.groupby('policy').agg(n=('alpha','size'),shrink=('alpha',lambda z:sum(z<1)),not_descent=('bTd',lambda z:sum(z<=0)),ratio_max=('ratio','max'),over=('ratio',lambda z:sum(z>1.000001))))
t=x[x.j==15]
r=t.groupby('policy').R.agg(['size','median',lambda s:s.quantile(.9),lambda s:sum(s>100)])
r.columns=['frames','R15','P90','over100']
print(r)
if len(t)==180:
 assert (x.groupby(['policy','frame']).size()==15).all()
 assert np.isfinite(x.select_dtypes('number')).all().all()
 r.to_csv(d/'damped15_summary.csv')
