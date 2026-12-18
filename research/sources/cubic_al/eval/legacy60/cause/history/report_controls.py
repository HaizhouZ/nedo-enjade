import numpy as np,pandas as pd
x=pd.read_csv('controlled_effect.csv')
v=['fb','swap_z','swap_xyz','no_scale','momentum']
linear=['linear_'+k for k in ['fb','z','xyz','no_scale','momentum']]
x[v]=np.expm1(x[v])*1e6
print('n',len(x),'max error ppm',abs(np.expm1(x[linear].values)*1e6-x[v].values).max())
s=x.groupby(['source','batch','j'])[v].mean()
s['Z']=s.swap_z-s.fb
s['XYZ']=s.swap_xyz-s.fb
s['currentFB']=s.fb-s.no_scale
s['currentC']=s.swap_xyz-s.no_scale
s['nonScale']=s.no_scale-s.momentum
s['current']=s.fb-s.momentum
s.to_csv('paired_controls_ppm.csv')
print('means',s.mean().round(3))
print('positive',(s>0).sum())
print('by round',s.groupby('j').mean().round(3).to_string())
a=s.groupby('source').mean()
print(a[['XYZ','currentFB','currentC','nonScale']].round(3))
print('scene positive',(a>0).sum())
sim=np.random.default_rng(317).integers(0,len(a),size=(50000,len(a)))
print(pd.DataFrame(np.quantile(a.values[sim].mean(axis=1),[.025,.975],axis=0),columns=a.columns).T.round(3))
print('tail',x[x.frame.isin([745,805,825,845,855,1075,1095,1195])][v].mean())
print('median',s.median().round(3))
