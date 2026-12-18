import pandas as pd,numpy as np
from pathlib import Path
v=[]
for f in sorted(Path('.').glob('feedback_*.npz')):
 _,ck,arm=f.stem.split('_')
 a=np.load(f)
 x,y=a['signals'].reshape(-1,2).T
 g=a['gains']
 v.append([ck,arm,((x>0)&(y<0)).sum(),((x<0)&(y>0)).sum(),g[1:].mean(),g[-1].mean(),g[1:].mean(axis=1).min(),g[1:].mean(axis=1).max()])
if v:
 d=pd.DataFrame(v,columns='start swap shrink_grow grow_shrink avg end lo hi'.split());print(d.to_string(index=False));d.to_csv('readout.csv',index=False)
