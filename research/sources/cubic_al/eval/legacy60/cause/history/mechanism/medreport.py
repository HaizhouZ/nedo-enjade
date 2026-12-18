from summary import *
for law in 'FC':
 t=pd.read_csv('mediated_'+law+'.csv');assert (t.ok==1).all() and t.status.max()==0 and t.diag.max()==0
 y=t[t.j==15];x=y[y.frame.isin(bad)]
 a=x.pivot(index='frame',columns='arm',values='R')
 print(law,a.round(1).to_string())
 r=y.groupby('arm').R.agg(['size','median',lambda s:s.quantile(.9),lambda s:sum(s>100)]);r.columns=['n','med','p90','over']
 for j in [3,5,10,15]:
  q=t[(t.j==j)&(t.frame.isin(bad))]
  r=r.join(q.groupby('arm')[['sz','R','Lmax','pmax']].median().add_suffix(str(j)))
 print(r[['med','p90','over','sz5','pmax5','Lmax15','R15']].round(1).to_string())
 r.to_csv('med_table_'+law+'.csv')
