import pandas as pd,numpy as np
a=pd.read_csv('local_effect.csv')
print('obs',len(a))
for k in ['fb','swap_z','swap_xyz','linear_fb','linear_z','linear_xyz']:
 a[k]=np.expm1(a[k])*1e6
a['effectZ']=a.swap_z-a.fb
a['effectXYZ']=a.swap_xyz-a.fb
a['predError']=a.linear_xyz-a.linear_fb-a.effectXYZ
v=['fb','swap_z','swap_xyz','effectZ','effectXYZ']
s=a.groupby(['source','batch','j'])[v].mean()
s.to_csv('intervention_ppm.csv')
print('arm means by round')
print(s.groupby('j').mean().round(3))
print('by family')
print(s.groupby('source').mean().round(3))
print('pair n positive / negative', (s>0).sum(),(s<0).sum())
print('means',s.mean().round(3))
print('median',s.median().round(3))
print('error',a.predError.abs().max())
print('by step up',s.groupby('j').apply(lambda b:(b>0).sum()).to_string())
w=s.groupby('source').mean()
print('n sources pos',(w>0).sum())
sims=np.random.default_rng(317).integers(0,len(w),size=(50000,len(w)))
print('cluster',np.quantile(w.values[sims].mean(axis=1),[.025,.975],axis=0).round(3))
print('excluding family', (w.sum()-w).min()/10,(w.sum()-w).max()/10)
print('tail8',a[a.frame.isin([745,805,825,845,855,1075,1095,1195])][v].mean())
