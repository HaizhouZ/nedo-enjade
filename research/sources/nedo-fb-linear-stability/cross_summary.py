"""Run over existing per-outer logs, no simulation or checkpoint updates."""
import pandas as pd
from pathlib import Path
import numpy as np
p=Path('cross')
fields=['force','net','fz','contact_z','bulk_z','soc']
rows=[]
def report(x,name):
    assert len(x)>0 and (x.ok==1).all()
    rows.append(dict(test=name,count=len(x),**x[fields].median().to_dict()))
for f in ['pcg','raw','half']:
    x=pd.read_csv(p/f'{f}_full.csv')
    for (model,v),q in x[x.outer==15].groupby(['dst','variant']):
        assert len(q)==(600 if v=='trajectory' else 60)
        report(q,f'{f}-{v}-{model}')
    if f!='pcg':
        x=pd.read_csv(p/f'{f}_zero.csv')
        report(x[x.outer==15],f'{f}-continuous-reset')
x=pd.read_csv(p/'parts.csv')
for (v,t),q in x[x.outer.isin([15,30,50])].groupby(['variant','outer']):
    assert len(q)==60
    report(q,f'component-{v}-{t}')
for f in ['mean5','more30']:
    q=pd.read_csv(p/f'roll_{f}.csv')
    assert len(q)==600
    report(q,f'continuous-{f}')
pd.DataFrame(rows).to_csv(p/'summary.csv',index=False)
x=pd.read_csv(p/'checked_params.csv')
y=x[x.model=='half'].copy()
assert len(y)==900 and y.frame.nunique()==60 and y.ok.min()==1 and y.finite.min()==1
assert y.d_check.max()<1e-9 and y.gd_check.max()<1e-4
assert (y.measured_bias-y.total_bias).abs().max()<1e-4
assert (y.unreg_bias+y.reg_bias-y.measured_bias).abs().max()<1e-4
assert (y.dz_phys+y.dz_reg-y.dz_total).abs().max()<1e-4
z=x[x.outer==15].pivot(index='frame',columns='model',values='net_z')
print('equilibrium repeat p50/max',(z.half-z.repeat).abs().median(),(z.half-z.repeat).abs().max())
for a,b in [('merit_up','physical_z'),('bias_up','measured_bias'),('unreg_bias_up','unreg_bias')]:y[a]=y[b]<0
for a in ['dz_raw','dz_phys','dz_reg','dz_total']:y[a+'_up']=y[a]>0
y['flip']=y.dz_phys_up&~y.dz_total_up
g=y.groupby('outer')
q=g[[i for i in y.columns if i.endswith('_up')]+['flip']].sum()
q=q.join(g[['unreg_bias','reg_bias','measured_bias']].mean()).join(g[['physical_z','net_z','dz_phys','dz_reg','dz_total']].median())
q.to_csv(p/'grad_summary.csv')
print(q.to_string())
print(q.iloc[:,:8].sum())
print('check',y.d_check.max(),y.gd_check.max())
