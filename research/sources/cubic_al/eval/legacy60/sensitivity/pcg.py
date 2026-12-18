import pandas as pd, numpy as np
x=pd.read_csv('fork.csv')
assert len(x)==60*3*7 and x.rhs_err.max()<1e-4
y=x.pivot(index=['frame','j'],columns='mode',values='R')
assert y.notna().all().all()
print('repeat',(y.repeat-y.fresh).abs().max(),x.rhs_err.max())
print('paired change %')
v=(y.div(y.fresh,axis=0)-1)*100
print(v.groupby(level='j').median().round(3).to_string());print(v.groupby(level='j').quantile(.9).round(3).to_string())
print('absolute')
s=x.groupby(['j','mode'])[['R0','R','step_um','diff_um','changed','matched']].median()
print(s.round(4).to_string())
s.to_csv('pcg_summary.csv')
for j,u in y.groupby(level='j'):
 print(j,'NeDO higher',(u.nedo>u.fresh).sum(),'relative to gap using sum', ((u.sum()-u.fresh.sum())/(u.nedo-u.fresh).sum()).round(3).to_dict())
print('repro NEDO')
b=pd.read_csv('../old.csv').query('outer in [5,10,15]').set_index(['frame','outer']).applied_rms_N.values*1000
print(np.percentile(abs(y.nedo.values/b-1),[50,90,100]))
