"""Summary of the late checkpoints and independent trajectories. Keep RMS choices separate."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from report import dirs,base,root
def read_rollout(folder,iteration,arm,rms):
    success=folder/f'{iteration}_scale_only.json'
    fail=folder/f'{iteration}_scale_only_failure.json'
    if not success.exists() and not fail.exists():return
    assert not (success.exists() and fail.exists())
    res=dict(model=arm,step=iteration,rms=rms,completed=success.exists())
    if success.exists():
        a=json.loads(success.read_text())[0]
        res.update(last=1800,angle=a['angle_deg'],slip=a['slip_m_s'],load=a['load_N'],force_mN=1000*a['force_rms_N'],p95_mN=1000*a['p95_force_rms_N'],net_N=a['net_force_N'])
    else:
        k=json.loads(fail.read_text())['frame']
        res.update(last=k)
        if k>1200:
            z=np.load(folder/f'{iteration}_scale_only_partial.npz')
            f=z['frames']
            assert f[0]==601 and f[-1]==k
            r=z['residual_N'][:600]
            m=z['metrics'][:600]
            log=next(p for p in [folder/f'{iteration}.log',folder/f'{iteration}_scale_only.log'] if p.is_file() and 'spin 1200 ' in p.read_text())
            angle=float(next(l.split()[2] for l in log.read_text().splitlines() if l.startswith('spin 1200 ')))
            res.update(angle=angle,slip=m[:,5].sum()/m[:,1].sum(),load=m[:,1].mean(),force_mN=np.median(r[:,0])*1000,p95_mN=np.quantile(r[:,0],.95)*1000,net_N=np.median(r[:,1]))
    return res
rows=[]
for arm,d in dirs.items():
 for i in [450000,500000]:
    rows.append(read_rollout(d/'run/rotation',i,arm,'global'))
 folder=d/'run/mixed' if d!=base else base/'run/rotation/rms_scope/cross/paired'
 rows.append(read_rollout(folder,500000,arm,'mix'))
a=pd.DataFrame([x for x in rows if x is not None])
a.to_csv(root/'all_rollouts.csv',index=False)
print(a.round(4).to_string(index=False))
d=pd.read_csv(root/'frames.csv').query("step>=400000")
p=d.query("phase=='warm'").pivot(index=['step','family','clip','frame'],columns='arm',values='force_mN')
if len(p)==27 and p.notna().sum().sum()==135:
 late=[]
 for name in dirs:
    x=p[name]; b=p['w96d1']
    late.append(dict(arm=name,pooled_med_mN=x.median(),pooled_p90_mN=x.quantile(.9),max_mN=x.max(),wins_vs_base=(x<b).sum(),paired_pct=((x/b).median()-1)*100))
 out=pd.DataFrame(late)
 out.to_csv(root/'late_validation.csv',index=False)
 print(out.round(3).to_string(index=False))
