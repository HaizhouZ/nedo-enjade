"""Common-start trial comparison. The trajectory source (mix) is scored separately."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parent
dest=root/sys.argv[1]
trial=pd.read_csv(dest/'trial.csv')
assert not trial.duplicated(['frame','j','arm']).any()
frames=sorted(trial.frame.unique())
if '--test' not in sys.argv:assert frames==list(range(605,1096,10))
quality=[]
arms=sorted(set(trial.arm)-{'ref'})
for k,f in trial.groupby('frame'):
    ref=f[f.arm=='ref'].set_index('j')
    assert len(ref)==480
    v=ref.loc[480]
    good=bool(ref.valid.all() and not ref.neg.any() and np.isfinite(ref.to_numpy(dtype=float) if 'arm' not in ref else ref.drop(columns='arm').to_numpy(dtype=float)).all())
    stable=bool(good and ref.loc[400].err_um<=1 and v.rms_N<=.0005 and v.soc_J<=1e-7)
    quality.append(dict(frame=k,stable=stable,err400_um=ref.loc[400].err_um,drift240_um=v.ref_drift_um,ref_mN=v.rms_N*1e3,soc_J=v.soc_J))
    with np.load(dest/f'state_{k}.npz') as z:
        m=z['mass'].astype(float)
        for name in arms:
            xx=z[name].astype(float)
            idx=f[f.arm==name].set_index('j').loc[[1,5,15]]
            err=np.sqrt(np.sum((xx-z['target'])**2*m,axis=(1,2))/m.sum())*1e6
            ok=idx.valid.eq(1).to_numpy()
            np.testing.assert_allclose(err[ok],idx.err_um.to_numpy()[ok],rtol=2e-6,atol=1e-4)
q=pd.DataFrame(quality)
q.to_csv(dest/'quality.csv',index=False)
x=trial[trial.arm.ne('ref')].copy()
assert x.groupby(['frame','arm']).size().nunique()==1 and (x.groupby(['frame','arm']).valid.diff().dropna()<=0).all()
x['rms_mN']=1000*x.rms_N
x['rot_um']=abs(x.dyn_um)
x['load_error_N']=abs(x.load_N-x.frame.map(trial.query("arm=='ref' and j==480").set_index('frame').load_N))
rows=[]
for split,filter_ in [('all',x.frame>0),('fast',x.frame.between(801,1000)),('stable',x.frame.isin(q.loc[q.stable,'frame']))]:
 p=x[filter_]
 for budget in [1,5,10,15,30,'33ms']:
    a=p[p.ms<=33].groupby(['frame','arm']).tail(1) if budget=='33ms' else p[p.j==budget]
    if a.empty:continue
    for name in arms:
        s=a[a.arm==name].set_index('frame')
        ref='w96d1_'+name.split('_')[1] if name!='mix' else 'w96d1_500000'
        if ref not in arms:continue
        r=a[a.arm==ref].set_index('frame')
        common=s.index.intersection(r.index)
        pair=common[s.loc[common,'valid'].eq(1)&r.loc[common,'valid'].eq(1)]
        rec=dict(split=split,budget=budget,arm=name,total=p.frame.nunique(),valid=int(s.valid.sum()),paired=len(pair),ms=s.ms.median(),avg_j=s.j.mean())
        for key in ('err_um','rms_mN','net_N','rot_um','load_error_N','soc_J'):
            u=s.loc[pair,key];v=r.loc[pair,key]
            rec.update({key:u.median(),key+'_p90':u.quantile(.9),key+'_wins':(u<v).sum(),key+'_pct':100*((u/v.replace(0,np.nan)).median()-1)})
        rows.append(rec)
s=pd.DataFrame(rows);s.to_csv(dest/'summary.csv',index=False)
print('reference quality',int(q.stable.sum()),len(q))
print(s[(s.split=='stable')&(s.budget==15)]['arm valid paired ms err_um err_um_wins rms_mN rms_mN_wins net_N load_error_N'.split()].round(3).to_string(index=False))
