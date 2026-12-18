import pandas as pd,numpy as np
f=pd.read_csv('splice_F.csv')
f=pd.concat([f[f.dir=='F'],pd.read_csv('blind_offset_F.csv')])
bad=[745,805,825,845,855,1075,1095,1195]
t=f[(f.j==15)&(f.ok==1)&(f.status==0)&(f['diag']==0)].copy()
t['hard']=t.R.where(t.frame.isin(bad));t['easy']=t.R.where(~t.frame.isin(bad))
r=t.groupby('arm',sort=False).agg(n=('R','size'),median=('R','median'),p90=('R',lambda x:x.quantile(.9)),over=('R',lambda x:sum(x>100)),tail8=('hard','median'),other52=('easy','median'))
for j in [3,5,15]:
 r=r.join(f[(f.j==j)&f.frame.isin(bad)].groupby('arm')[['sz','pmax','Lmax','R']].median().add_suffix(str(j)))
r=r.reindex(f.arm.unique())
r['failed']=60-r.n.fillna(0)
print(r[['n','median','p90','over','tail8','other52','sz3','pmax5','Lmax15','failed']].round(2).to_string())
r.to_csv('offset_summary.csv')
print(t[t.frame.isin(bad)].pivot(index='frame',columns='arm',values='R').round(1))
