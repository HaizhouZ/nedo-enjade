from pathlib import Path
import pandas as pd,numpy as np
d=Path(__file__).resolve().parent
b=[745,805,825,845,855,1075,1095,1195]
def load(name):
 return pd.concat([pd.read_csv(f) for f in d.glob(name+'_?.csv') if f.stat().st_size>500],ignore_index=True)
u=load('fixed');z=load('own')
u['tail']=u.frame.isin(b);z['tail']=z.frame.isin(b)
w=pd.read_csv(d.parents[3]/'checks.csv')
w=w[w.arm.isin(['cubic_al_control_fb','cubic_al_embedded'])].copy();w['law']=w.arm.map({'cubic_al_control_fb':'F','cubic_al_embedded':'C'})
keys=['law','step']
panel=u[(u.j==3)&u['tail']].groupby(keys+['model']).gainZ.median().unstack()
t=z[(z.j==3)&z['tail']].groupby(keys).agg(ownZ=('sz','median'),back=('backZ','mean'))
t=t.join(panel).join(w.set_index(keys)[['valid','R15_mN','P90_mN']])
print(t.round(3).to_string());t.to_csv(d/'checkpoint_panel.csv')
print('controls all training checkpoints, shared state')
for (l,m),a in u[(u.j==3)&u['tail']].groupby(['law','model']):
 print(l,m, a.groupby('step').gainZ.median().round(2).values)
