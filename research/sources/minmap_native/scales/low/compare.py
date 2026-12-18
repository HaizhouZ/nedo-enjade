from pathlib import Path
import pandas as pd,numpy as np
here=Path(__file__).resolve().parent
d=here.parents[1]
summary=[]
for label,path in [(100,here.parent/'detail_M.csv'),(50,here/'steps_50.csv')]:
 x=pd.read_csv(path)
 assert len(x)==900
 x['gain']=np.exp(np.log(x[['M_gain'+a for a in 'xyz']]).mean(axis=1))
 x['dx']=np.sqrt((x[['actual'+a for a in 'xyz']]**2).mean(axis=1))
 x['scale']=np.sqrt((x[['scale'+a for a in 'xyz']]**2).mean(axis=1))
 x['gradup']=x.training_grad<0
 v=x.groupby('j')[['Kload','K90','Kmax','gain','scale','dx','M_gainz','scalez','actualz','R']].median()
 v['prefer_up']=x.groupby('j').gradup.sum()
 v['scale_input']=label
 summary.append(v)
y=pd.concat(summary).sort_index()
print(y.loc[[1,2,3,4,5,10,15]].round(3).to_string())
y.to_csv(here/'steps_summary.csv')
rows=[]
for kind,s,path in [('MinMap',100,d/'eval/cold_50_500000.csv'),('MinMap',50,here/'cold_50_s50.csv'),('PCG',100,d/'eval/pcg_inner20.csv'),('PCG',50,here/'pcg_inner20.csv')]:
 if not path.exists():continue
 q=pd.read_csv(path)
 if len(q)!=60*(51 if kind=='MinMap' else 16):continue
 for j in [0,1,3,5,10,15,50]:
  xx=q[q.outer==j].set_index('frame').applied_rms_N*1000
  if len(xx)==0:continue
  assert len(xx)==60
  rows.append([kind,s,j,xx.count(),xx.median(),xx.quantile(.9),xx.max(),(xx>100).sum()])
v=pd.DataFrame(rows,columns='solver scale j n median p90 max above100'.split())
print(v.round(3).to_string(index=False))
v.to_csv(here/'cold.csv',index=False)
for s,path in [(100,here.parent/'branch_M.csv'),(50,here/'branch_50.csv')]:
 if not path.exists():continue
 data=pd.read_csv(path)
 if len(data)!=1680:continue
 x=data.pivot(index=['j','frame'],columns='factor',values='R')
 assert data.groupby(['frame','j']).dx0.nunique().max()==1
 assert np.quantile(abs(x[1.]/x[1.00000001]-1),.99)<1e-4
 out=[]
 for j,q in x.groupby(level=0):
  b=q[1.]
  out.append([s,j,b.median(),(q[1.2]<b).sum(),(q[.8]<b).sum(),100*(q[1.2]/b-1).median(),100*(q[.8]/b-1).median()])
 m=pd.DataFrame(out,columns='scale j R up_wins down_wins up_pct down_pct'.split())
 print(m.round(3).to_string(index=False))
 m.to_csv(here/f'single_{s}.csv',index=False)
