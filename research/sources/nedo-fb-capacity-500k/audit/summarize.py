from pathlib import Path
import numpy as np,pandas as pd,json
root=Path(__file__).resolve().parent
arms=['w64d1','w96d1','w128d1','w96d2','w128d2']
summary=[]
for arm in arms:
 p=root/arm
 i,b,t=[pd.read_csv(p/(s+'.csv')) for s in ('inference','backward','real')]
 summary.append(dict(model=arm,replayed=len(i),fast_max=i.fast_dx_rel.max(),ref_max=i.ref_dx_rel.max(),trial_abs_m=i.trial_diff.max(),fixed_vjp_max=b.grad_rel.max(),real_batches=len(t),real_valid=int(t.valid.sum()),real_vjp_max=t.grad_rel.max(),replay_last=i.frame.max()))
a=pd.DataFrame(summary)
a.to_csv(root/'summary.csv',index=False)
print(a.to_string(index=False))
repeat=pd.read_csv(root/'w128d1/paired_accum.csv')
assert repeat.groupby(['frame','precision','outer']).size().eq(5).all()
r=repeat.groupby(['precision','outer'])[['trial_maxabs','dx_rel','logs_maxabs','anchor_maxabs','bulk_rel','presolve_rel','balance_rel']].max()
r.to_csv(root/'repeat_summary.csv')
print(r.loc[[(32,1),(32,15),(64,1),(64,15)]].to_string())
long=[]
for model in ('w96d1','w128d1'):
 a,b=[root/(model+'-'+suffix) for suffix in 'ab']
 va,vb=[np.load(p/'summary.npz') for p in (a,b)]
 sa,sb=[json.loads((p/'status.json').read_text()) for p in (a,b)]
 long.append(dict(arm=model,last_a=sa['last'],last_b=sb['last'],count_a=sa['error']['status'][0],count_b=sb['error']['status'][0],**{k+'_identical':np.array_equal(va[k],vb[k]) for k in va}))
pd.DataFrame(long).to_csv(root/'long_summary.csv',index=False)
