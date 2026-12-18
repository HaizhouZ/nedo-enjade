from pathlib import Path
import pandas as pd,numpy as np
d=Path('eval/secant')
r={}
for f in d.glob('path_500000_*.csv'):
 a=pd.read_csv(f).query("j<=50")
 label=f.stem.split('_',2)[-1]
 r[label]=a.pivot(index='frame',columns='j',values='R').reindex(index=range(615,1200,20),columns=[0,1,5,10,15,20,30,50])
summ=[];rel=[]
for l,m in r.items():
 if m[50].count()<30:
  print(l,m[50].count(),'of 30')
 t={'method':l,'n':m[50].count(),**{f'R{j}':m[j].median() for j in (5,10,15,30,50)}}
 for i,j in [(5,15),(15,30),(30,50)]:t[f'drop{i}_{j}']=100*(1-((m[j]/m[i])**(1/(j-i))).median())
 summ.append(t)
 for j in (5,10,15,30,50):
  z=(m[j]/r['raw'][j]-1).dropna()*100
  if not len(z):continue
  rel.append(dict(method=l,j=j,n=len(z),wins=(z<0).sum(),delta_pct=z.median(),p10=z.quantile(.1),p90=z.quantile(.9)))
s=pd.DataFrame(summ);s.to_csv(d/'paths.csv',index=False)
p=pd.DataFrame(rel);p.to_csv(d/'changes.csv',index=False)
print(s.round(3).to_string(index=False))
print(p[p.j.isin([15,50])].round(3).to_string(index=False))
if (d/'tangent/diag_500000.csv').exists():
 a=pd.read_csv(d/'tangent/diag_500000.csv').query("j<=50")
 for v in ['normal','tangent','geometry','tangent_only']:a[v]=a['c_'+v]/a.c_fixed
 a['excess']=a.c_raw/a.c_fixed-1
 assert (a.excess-a.normal-a.tangent-a.geometry).abs().max()<.0001
 print('tangent',len(a));print(a.groupby('j')['normal tangent geometry tangent_only excess'.split()].median().round(3))
 print(a[['normal','tangent','geometry','tangent_only','excess']].median().round(3).to_dict())
 b=pd.read_csv(d/'tangent/branch_500000.csv').query("j<=50")
 u=b.pivot(index=['frame','j'],columns='variant',values='post')
 z=u.div(u.native,axis=0)-1
 print('one-step delta%', (z.median()*100).round(2).to_dict())
 print('one-step better', (z<0).sum().to_dict())
 z.to_csv(d/'tangent/paired.csv')
