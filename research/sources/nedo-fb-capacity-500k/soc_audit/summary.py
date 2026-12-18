import pandas as pd
import numpy as np
v=pd.concat([pd.read_csv(m+'/train_detail.csv') for m in ['w96d1','w128d1']])
v=v[v.valid==1].copy()
v['change']=v.raw_common*v.native_common<0
v['toshrink']=v.change&(v.raw_common<0)
v['tobigger']=v.change&(v.raw_common>0)
v['nonzero']=v.grad_norm>0
v['worse']=v.before_N<v.after_N
v['worse_shrink']=v.worse&v.toshrink
v.to_csv('batch.csv',index=False)
print(v.iloc[:,-6:].sum(),v[v.change].nonzero.sum(),v[v.toshrink].nonzero.sum())
m=pd.read_csv('w96d1/matched.csv')
assert m.eligible.eq(1).all()
assert ((m[['bias_x','bias_y','bias_z']].mul(m.total_slope,axis=0))>0).all().all()
for p in ['w96d1/check.csv','w128d1/check.csv']:
 assert pd.read_csv(p).iloc[:,2:].eq(0).all().all()
assert pd.read_csv('w96d1/verify.csv',header=None).iloc[:,2:].eq(0).all().all()
a=pd.read_csv('w96d1/intervention.csv')
assert a[a.multiplier==1].groupby('j').rms_N.nunique().max()==1
assert a[a.valid==0].rms_N.isna().all()
v=pd.read_csv('soc.csv')
assert np.max(abs(v.code-v.fixed))<1e-4
assert np.max(abs(v['full']-v['x']-v.l-v.geometry-v['set']))<1e-6
b=pd.read_csv('contact.csv')
assert abs(b.pre_W-b.pre_check).max()<.005
print('passed')
