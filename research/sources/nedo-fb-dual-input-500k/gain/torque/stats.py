import pandas as pd,numpy as np
from pathlib import Path
root=Path(__file__).resolve().parent
df=pd.read_csv(root/'paired/trial.csv')
assert len(df)==50*8*15 and not df.duplicated(['frame','arm','j']).any()
assert np.isfinite(df.select_dtypes('number')).all().all()
np.testing.assert_allclose(df.inertia_Nm,df.internal_Nm+df.contacts_Nm-df.residual_Nm,atol=1e-7)
df['self_Nm']=df.contacts_Nm-df.sphere_Nm-df.ground_Nm
df['slip']=df.slip_power_Nm_s/df.load_N
df['traction']=df.tan_N/df.load_N
df['ctrl_log']=df.ctrl_log.abs()
df['lever']=df.radius_load_Nm/df.load_N
df['align']=df.tangential_Nm/(.6*df.radius_load_Nm)
print('valid',df.groupby('arm').valid.sum().to_dict())
core=df[df.frame.between(801,1000)]
assert core.valid.all()
def group(x,keys):
 g=x.groupby(keys)
 d=g.mean(numeric_only=True)
 d['rms_mN']=d.rms_N*1e3
 d['slip']=d.slip_power_Nm_s/d.load_N
 d['traction']=d.tan_N/d.load_N
 d['lever']=d.radius_load_Nm/d.load_N
 d['align']=d.tangential_Nm/(.6*d.radius_load_Nm)
 d['sat_frac']=d.saturated_N/d.load_N
 return d
byround=group(core,['j','arm'])
byround.to_csv(root/'rounds.csv')
byframe=core[core.j==15].set_index(['arm','frame']).sort_index()
byframe.to_csv(root/'same_state.csv')
df['phase']=(df.frame-1)//100*100
group(df[df.j==15],['phase','arm']).to_csv(root/'phases.csv')
cols=['rms_mN','load_N','tangential_Nm','traction','align','lever','inertia_Nm','residual_Nm','omega_change_rad_s','slip']
print(byround.loc[15,cols].round(6).to_string())
m=byround.unstack()
for a in ['L120','D120','C120','L80']:
 print(a,'minus base')
 print((m.xs(a,level=1,axis=1)-m.xs('base',level=1,axis=1))[['rms_mN','load_N','tangential_Nm','inertia_Nm','residual_Nm','slip','omega_change_rad_s']].loc[[1,2,3,5,8,10,12,15]].round(6).to_string())
fields=['rms_N','load_N','tangential_Nm','inertia_Nm','residual_Nm','slip','omega_change_rad_s','contacts_Nm','net_z_N']
rows=[]
for a in ['L120','L80','D120','C120','D80','C80','repeat']:
 delta=byframe.loc[a]-byframe.loc['base']
 for key in fields:
    t=delta[key]
    rows.append(dict(arm=a,metric=key,below=(t<0).sum(),mean=t.mean(),median=t.median(),min=t.min(),max=t.max()))
p=pd.DataFrame(rows);p.to_csv(root/'deltas.csv',index=False)
print(p.pivot(index='arm',columns='metric',values='below').to_string())
