import pandas as pd, numpy as np
from pathlib import Path
r=[]
for path in sorted(Path('.').glob('cross_*.npz')):
 ck,method=path.stem.split('_')[1:]
 t=pd.read_csv(path.with_suffix('.csv'))
 q=np.load(path)
 f,c,w=q['trace'].transpose(2,0,1,3).reshape(3,-1,3)
 mask=q['paired'].ravel()
 choice={'FFF':False,'FFP':mask,'FFO':~mask,'FFS':True}[method]
 edited=(w[:,2]*f[:,2])<0
 check=np.where(choice, c[:,2],f[:,2])
 assert np.allclose(np.abs(w),np.abs(f))
 assert np.array_equal(np.sign(w[:,2]),np.sign(check))
 v=t.query("step>=50")
 r.append([ck,method,len(f),mask.sum(),sum(edited),sum(edited&(f[:,2]>0)),sum(edited&(f[:,2]<0)),v.gain.mean(),v.gain.iloc[-1]])
a=pd.DataFrame(r,columns='ck method n eligible changed grow shrink avg end'.split())
print(a.round(4).to_string(index=False))
a.to_csv('bracket_effect.csv',index=False)
