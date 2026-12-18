import pandas as pd,numpy as np
d=pd.read_csv('qsteps.csv',dtype={'model':str})
d['phase']=d.step%2
d['gain']='constant'
for key in ['gain','phase','step']:
 a=d[(d.step>=5)&(d.seed<8)].copy()
 a['cross']=a.signed/a.alpha
 a['norm']=a['cross']/a.alpha
 t=a.groupby(['model','kappa',key])[['cross','norm']].mean()
 z=(t['cross']/t['norm']).rename('w_'+key)
 d=d.join(z,on=['model','kappa',key])
 x=d['w_'+key]/d.alpha
 d['score_'+key]=d.signed*(2*x-x*x)
d=d[(d.step>=5)&(d.seed>=8)]
d.to_csv('cycle.csv',index=False)
print(d.groupby('model')[['score_gain','score_phase','score_step','signed']].mean().round(3))
print(d[d.model=='hard_w96d1'].groupby(['kappa','phase'])[['w_phase','alpha','ratio']].median())
print((d[(d.step==30)&(d.model=='hard_w96d1')].energy>1).sum())
