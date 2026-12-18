import pandas as pd,numpy as np
t=pd.concat([pd.read_csv('splice_'+i+'.csv') for i in 'FC'])
bad=[745,805,825,845,855,1075,1095,1195]
g=['law','dir','arm']
q=t.query('j==15 and ok==1 and diag==0 and status==0').copy()
q['tail']=q.R.where(q.frame.isin(bad))
q['rest']=q.R.where(~q.frame.isin(bad))
r=q.groupby(g,sort=False).agg(n=('R','size'),med=('R','median'),p90=('R',lambda x:x.quantile(.9)),over=('R',lambda x:sum(x>100)),tail8=('tail','median'),rest=('rest','median'))
for j in (3,5,15):
 r=r.join(t[(t.j==j)&t.frame.isin(bad)].groupby(g)[['sz','pmax','Lmax','R']].median().add_suffix(str(j)))
print(r[['n','med','p90','over','tail8','rest','sz3','pmax5','Lmax15']].round(2).to_string())
r.to_csv('splice_summary.csv')
y=t.query('law=="F" and dir=="F" and arm=="self"').copy()
y['bad']=y.frame.isin(bad)
u=y[['ff','fc','cf','cc']];y[['ff','fc','cf','cc']]=np.exp(u)
print(y.groupby(['bad','j'])[['ff','fc','cf','cc']].median().round(3))
