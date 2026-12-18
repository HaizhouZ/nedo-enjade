import numpy as np,pandas as pd
a=pd.read_csv('verified.csv')
z=pd.read_csv('pcg_native.csv');z.method='pcg_line'
t=pd.concat([a,z])
assert len(t)==720 and not t.isna().any().any()
print(t.groupby('method')[['rhsErr','matErr','dxErr']].max())
def calc(x):
 return pd.Series(dict(n=len(x),min=x.ratio.min(),median=x.ratio.median(),max=x.ratio.max(),bpos=sum(x.bTd>0),above=sum(x.ratio>1.1),no_decrease=sum(x['drop']<0),flip=sum((x.bTd>0)&(x.post>0)),flipZ=sum((x.bZdZ>0)&(x.postZ>0)),rise=sum(x.preR<x.postR),RHSrise=sum(x.preRHS<x.postRHS),post_med=x.postR.median(),d=x.dxum.median()))
s=t.groupby('method').apply(calc,include_groups=False)
print(s.round(5).to_string());print(t.groupby(['method','j']).apply(calc,include_groups=False).round(3).to_string())
s.to_csv('pcg_summary.csv');print('alpha',z.ratio.round(5).value_counts().sort_index())
