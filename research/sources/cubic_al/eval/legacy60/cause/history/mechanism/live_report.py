from summary import *
a=pd.concat([pd.read_csv(f'live_{k}.csv') for k in 'FC'])
print(a[['error','status','diag']].max())
t=a[a.j==15].copy()
g=['law','direction','scale']
r=t.groupby(g).R.agg(['size','median',lambda z:z.quantile(.90),lambda z:(z>100).sum()])
r.columns=['n','med','p90','over']
for j in (3,5,10,15):
 q=a[(a.j==j)&a.frame.isin(bad)]
 r=r.join(q.groupby(g)[['sz','Lmax','pmax','R']].median().add_suffix(str(j)))
print(r[['n','med','p90','over','sz3','pmax5','Lmax15','R15']].round(1).to_string())
r.to_csv('live_table.csv')
