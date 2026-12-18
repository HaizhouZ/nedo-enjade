import sys
import json,numpy as np
from pathlib import Path
models=['native','raw','projected']
for name in models:
 if not Path(name+'.done').exists():continue
 a=[json.loads(l) for l in open(name+'/train.jsonl') if '"seconds"' in l]
 print(name,6000/a[-1]['seconds'],np.mean([r['accepted_fraction'] for r in a]),max(r['memory_gib'] for r in a),[r['source'] for r in a[1::6]])
if Path('complement/'+(sys.argv[1] if len(sys.argv)>1 else 'common')+'.npz').exists():
 s=np.load('complement/'+(sys.argv[1] if len(sys.argv)>1 else 'common')+'.npz')
 for j in [1,5,15]:
  for m in models:
   keys=[f'{k}_{m}_{j}' for k in range(605,1201,10)]
   X=[s[k] for k in keys]
   L,ft,R,g,phi,v,tphi,P,gap,c,ct=np.vstack(X).T
   print(j,m,'rhs',np.median([s['rhs_'+k] for k in keys]),'load',L.sum()/60,'slip',L@v/L.sum(),'nfb tfb um',1e6*np.sqrt(np.mean(phi**2)),1e6*np.sqrt(np.mean(tphi**2)),'gap W',gap.sum()/60,'fraction',gap.sum()/(R@v))
if Path('eval/panel.json').exists():
 rows=json.load(open('eval/panel.json'))
 for j in [15,50,200]:
  a=np.array([[r['curve'][j] if len(r['curve'])>j else None for r in rows if r['model']==m] for m in models],float)
  print(j,np.nanmedian(a,1),np.isfinite(a).sum(1),(a<a[0]).sum(1))
out=Path('eval')
for tag in ['fb'+m+'_settled' for m in models]:
 p=Path('rollout')/(tag+'.npz')
 if not p.exists():continue
 d=np.load(p);print(tag,len(d['stats']),str(d['error']))
 if len(d['stats'])!=1800:continue
 q=d['trial'][599:].reshape(-1,5,2601,3)
 if tag.endswith('settled'):q[0]=d['q'][599].reshape(5,2601,3)
 z=q[...,0].astype(float)+1j*q[...,1]
 phi=np.rad2deg(np.unwrap(np.angle((z*z[:1].conj()).sum(-1)),axis=0))
 m=d['metrics'][600:1200,-1,0].astype(float).sum(0)
 print('layers at 4s',phi[600].round(2),'mean 3/4/6s',phi.mean(1)[[300,600,1200]].round(3),'slip',m[5]/m[1],'peak speed',d['stats'][:,1].max(),'max abs coordinate',np.max(abs(q)))
