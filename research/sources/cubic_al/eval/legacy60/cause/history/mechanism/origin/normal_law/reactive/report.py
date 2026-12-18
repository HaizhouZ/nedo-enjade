import pandas as pd,numpy as np,sys
key=sys.argv[1] if len(sys.argv)>1 else 'result'
a=pd.read_csv(key+'.csv')
bad=[745,805,825,845,855,1075,1095,1195]
print(a.valid.mean(),a.err.max())
idx=['train','steps','mode']
y=a[a.j==15].copy()
y['tail8']=y.R.where(y.frame.isin(bad))
res=y.groupby(idx,sort=False).agg(n=('R','size'),med=('R','median'),p90=('R',lambda x:x.quantile(.9)),over=('R',lambda x:(x>100).sum()),hard=('tail8','median'),rhs=('rhs','median'),rhs90=('rhs',lambda x:x.quantile(.9)))
z=a[a.j==3].groupby(idx)[['gainZ','sz','R']].median()
res=res.join(z)
print(res.round(3).to_string())
res.to_csv(key+'_summary.csv')
