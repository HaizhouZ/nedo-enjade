"""Compare only archived per-iteration trial force curves. All RMS use 3-vector norm per free vertex."""
from pathlib import Path
import pandas as pd
import numpy as np
out=Path(__file__).resolve().parent
base=out.parent
s=base/'contact3/official_spin_audit'
f=pd.read_csv(base/'fb_native_ep/fixed60/rhs.csv')
with np.load(base/'fb_native_ep/fixed60/contact.npz') as z:
 assert max(abs(z[f'rhs_{k}_FB500_{j}']-v) for k,j,v in zip(f.frame,f.iteration,f.rhs_rms))<1e-12
assert (base/'fb_native_ep/rollout/PCG5x8_settled.npz').samefile(base/'contact3/rollout/PCG5x8_settled.npz')
cold=f.pivot(index='frame',columns='iteration',values='rhs_rms')*np.sqrt(3)
c=pd.read_csv(s/'balance/control.csv',dtype={'model':str})
p=pd.read_csv(base/'contact3/paired_load.csv')
warm=p[p.method=='fb'].pivot(index='frame',columns='iter',values='rms')*np.sqrt(3)
detail=[]
def add(mode,model,data):
 z=data[[0,1,5,15]].copy()
 assert z.shape[0]==(60 if mode=='shared_cold' else 120) and (z>0).all().all()
 z.columns=['r0_N','r1_N','r5_N','r15_N']
 z['r5_over_r1']=z.r5_N/z.r1_N
 z['r15_over_r5']=z.r15_N/z.r5_N
 z['r15_over_r1']=z.r15_N/z.r1_N
 z['mode'],z['model']=mode,model
 detail.append(z.reset_index())
add('shared_cold','FB500',cold)
add('continuous','FB500',warm)
for model in ['05','08']:
 a=c[(c.model==model)&(c.variant=='shared_cold_exact')].pivot(index='frame',columns='outer',values='rms_N')
 assert a.index.equals(cold.index)
 add('shared_cold',model,a)
 add('continuous',model,pd.read_csv(s/'shrink'/f'{model}_all.csv').pivot(index='frame',columns='outer',values='rms_N').loc[warm.index])
 print(model,'cold frames lower RMS at 15',sum(a[15]<cold[15]),'lower ratio 1-15',sum(a[15]/a[1]<cold[15]/cold[1]),'lower ratio 5-15',sum(a[15]/a[5]<cold[15]/cold[5]))
x=pd.concat(detail)
x.to_csv(out/'cubic_fb_frames.csv',index=False)
tab=x.drop(columns='frame').groupby(['mode','model']).median()
tab.to_csv(out/'cubic_fb_summary.csv')
print(tab.round(6).to_string())
