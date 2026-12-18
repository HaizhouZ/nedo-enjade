import numpy as np,pandas as pd,sys
from pathlib import Path
out=[];stats=[]
pref=sys.argv[1] if len(sys.argv)>1 else ''
for law in ['fb','matched','soft','normal']:
 f=Path(pref+law+'.csv')
 if not f.exists():continue
 x=pd.read_csv(f)
 assert len(x)==30*12*16
 assert x.err.max()<.05
 obs=x.query("period==0 and phase==0 and iteration==1").copy()
 obs['kratio']=obs.k_hi/obs.k_lo
 obs['dxratio']=obs.delta_dx/obs.dx
 obs['gratio']=obs.delta_rhs/obs.pre_rhs
 obs['ratio']=obs.dx_hi/obs.dx_lo
 stats.append(obs.assign(law=law))
 y=x.query("phase in [1,-1]").copy()
 y['last']=y.iteration==16
 y['kf']=np.where(y.sign==1,y.k_hi,y.k_lo)
 y['kgain']=y.k_hi/y.k_lo
 y['dxrel']=y.delta_dx/y.dx
 y['improved']=y.post_applied<y.pre_applied
 by=y.groupby(['frame','period'])
 s=by[['pre_applied','post_applied','pre_rhs','post_rhs','dx','dxrel','delta_dx','improved','kf','kgain']].mean()
 s['last']=y.query("iteration==16").groupby(['frame','period']).post_applied.mean()
 s['tail']=y.query("iteration>8").groupby(['frame','period']).post_applied.mean()
 s['peak']=y.groupby(['frame','period','phase']).post_applied.max().groupby(level=[0,1]).mean()
 s['rms']=np.sqrt(y.assign(squared=y.post_applied**2).groupby(['frame','period']).squared.mean())
 s['fixed_base']=x.query('phase==0').groupby('frame').post_applied.mean().reindex(s.index,level=0)
 s['same_repeat']=x.query('phase==2').groupby('frame').post_applied.mean().reindex(s.index,level=0)
 for key in ['post_applied','post_rhs','last','tail','peak','rms','kf']:
  s[key+'_vsDC']=s[key]/s[key].xs(0,level='period').reindex(s.index,level=0)
 s['vsbase']=s.post_applied/s.fixed_base
 s['noise']=s.same_repeat/s.fixed_base
 s['worse']=s.post_applied_vsDC>1
 out.append(s.reset_index().assign(law=law))
o=pd.concat(stats)
o.to_csv(pref+'instant.csv',index=False)
print(o.groupby('law')[['k_lo','k_hi','kratio','gratio','dxratio','ratio','alignment']].median().round(3).to_string())
r=pd.concat(out)
r.to_csv(pref+'paired.csv',index=False)
g=r.groupby(['law','period'])
s=g.median(numeric_only=True);s['worse']=g.worse.sum()
s.to_csv(pref+'summary.csv')
print(s[['fixed_base','kf','post_applied','post_applied_vsDC','last','tail_vsDC','post_rhs_vsDC','rms_vsDC','noise','worse']].round(3).to_string())
