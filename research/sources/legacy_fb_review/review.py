"""Recompute summaries of old FB500 only from archived records."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
out=Path(__file__).resolve().parent
base=out.parent
weights=base/'official_fb/train/weights_500000.pt'
assert hashlib.sha256(weights.read_bytes()).hexdigest()==(base/'fb_native_ep/fixed60/sha256.txt').read_text().split()[0]
x=pd.read_csv(base/'contact3/paired_load.csv')
assert len(x)==120*16*2 and np.isfinite(x.select_dtypes('number')).all().all()
a,b=[x.loc[x.method==s].drop(columns='method').set_index(['frame','iter']).sort_index() for s in ['fb','pcg']]
assert a.index.equals(b.index) and a.index.is_unique
d=(a.xs(0,level='iter')-b.xs(0,level='iter')).abs()
assert d.rms.max()<1e-8 and d.drop(columns='rms').max().max()==0
rows=[]
for j in range(1,16):
 u,v=[t.xs(j,level='iter') for t in (a,b)]
 assert list(u.index)==list(range(605,1201,5))
 for label,mask in [('all',v.angle!=0),('positive',v.angle>0),('negative',v.angle<0)]:
  p,q=u[mask],v[mask]
  if q.empty:continue
  l,r=p.angle,q.angle
  rows.append(dict(outer=j,pcg_correction=label,frames=len(p),same_sign=(l*r>0).sum(),smaller_abs=(abs(l)<abs(r)).sum(),slope_pct=100*(l@r)/(r@r),median_ratio_pct=100*(l/r).median(),fb_median_urad=l.median()*1e6,pcg_median_urad=r.median()*1e6,fb_rms_mN=p.rms.median()*1e3,pcg_rms_mN=q.rms.median()*1e3,pcg_lower_rms=(q.rms<p.rms).sum()))
a.join(b,lsuffix='_fb',rsuffix='_pcg').to_csv(out/'pairs.csv')
z=pd.DataFrame(rows)
z.to_csv(out/'summary.csv',index=False)
print(z.query('outer==15').round(3).to_string(index=False))
for name in ('friction130','friction130_small'):
 z=pd.read_csv(base/'schur_unit'/f'{name}.csv')
 assert z.replay.max()<1e-4 and z.err.max()<1e-6
 t,y=z.old_rot,z.exact
 print(name,len(t),sum(t*y>0),100*t.dot(y)/y.dot(y),100*(t/y).median())
