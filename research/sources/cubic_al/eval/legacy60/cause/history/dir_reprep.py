import numpy as np,pandas as pd
x=pd.read_csv('dir_rep.csv')
x['code']=x.arm.str[:-1]
bad=[745,805,825,845,855,1075,1095,1195]
x['bad']=x.frame.isin(bad)
x['tail']=x.R.where(x.bad);x['rest']=x.R.where(~x.bad)
r=x.groupby('arm').agg(n=('R','size'),median=('R','median'),p90=('R',lambda x:x.quantile(.9)),over=('R',lambda x:sum(x>100)),tail=('tail','median'),rest=('rest','median'))
print(r.round(2))
r.to_csv('dir_reps_summary.csv')
a=x.groupby(['code','frame']).R.median().unstack(0);print(a.loc[bad].round(2));print((a.loc[bad].T<a.loc[bad].base).sum(axis=1))
print(r.groupby(r.index.str[:-1]).median().round(2))
