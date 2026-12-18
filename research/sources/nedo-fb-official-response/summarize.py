from stats import *
from pathlib import Path
import json
def held(cfg,k='500000'):
 d={}
 for s in ('','seed7421','seed2511'):
  file=Path('held')/cfg/s/(k+'.json')
  if not file.exists():return {}
  a=json.load(file.open());assert a['iterations']==50
  for r in a['records']:
   d.setdefault((s,r['family']),{})[r['outer']]=r
 assert len(d)==27
 return d
def percent(v):
 return ['%.5g'%q for q in np.percentile(v,[50,90])]
if __name__=='__main__':
 for p in sorted(Path('long').glob('*/*npz')):
  a=np.load(p);print(p.parent.name,p.stem[:6],len(a['frames']),round(a['angle_deg'][-1].mean(),1),np.round(np.percentile(a['residual_N'],[50,90],axis=0).flatten(),5),percent(a['soc_J'].sum(1)))
 x=held('baseline')
 for cfg in sorted(Path('held').glob('*')):
  y=held(cfg.name)
  if not y:continue
  for j in x:
   a=x[j][min(x[j])];b=y[j][min(y[j])]
   assert all(a[k]==b[k] for k in ('clip','frame','fingerprint','target_sha','hz'))
  for t in (15,50):
   vx,vy=[set(i for i,j in d.items() if j.get(t,{}).get('valid')) for d in (x,y)]
   both=sorted(vx&vy)
   line=[cfg.name,t,len(vy),len(both)]
   for f in ('force_rms_N','net_N','soc_J'):
    a,b=[np.array([d[i][t][f] for i in both]) for d in (x,y)]
    line.extend(['%.3g'%np.median(a),'%.3g'%np.median(b),int((b<a).sum())])
   print(*line)
