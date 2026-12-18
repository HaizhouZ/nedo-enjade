import json,numpy as np
from pathlib import Path
out=Path('eval380')
for tag in ['fb380000','fbOld','fb380000_settled','fbOld380_settled']:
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
 np.savetxt(out/(tag+'.csv'),np.c_[np.arange(600,1801),phi,phi.mean(1)],delimiter=',',header='frame,inner,L2,L3,L4,outer,mean',comments='')
for path in ['../official_fb/eval/500000.json','eval/380000.json']:
 if Path(path).exists():
  r=np.array(json.load(open(path))['curve']);print(path,len(r)-1,[r[j].item() for j in [0,15,30,50,100,200] if j<len(r)],np.median(r[151:]))
if not (out/__import__('os').getenv('PANEL','panel.json')).exists():quit()
s=json.load(open(out/__import__('os').getenv('PANEL','panel.json')))
a,b=[[x for x in s if x['model']==k] for k in ('baseline','newdual')]
assert all((x['src'],x['path'],x['frame'])==(y['src'],y['path'],y['frame']) for x,y in zip(a,b))
def curve(rows):return np.array([x['curve']+[None]*(201-len(x['curve'])) for x in rows],float)
u,v=curve(a),curve(b)
print('paired frames',len(u),'initial',abs(u[:,0]-v[:,0]).max())
for j in [15,30,50,100,200]:
 ok=np.isfinite(u[:,j]+v[:,j]);print(j,'valid',np.isfinite(u[:,j]).sum(),np.isfinite(v[:,j]).sum(),'medians',np.median(u[ok,j]),np.median(v[ok,j]),'wins',(v[ok,j]<u[ok,j]).sum(),'/',ok.sum())
for i in range(0,len(u),3):
 print(a[i]['src'],np.nanmedian(u[i:i+3,[15,30,200]],0),np.nanmedian(v[i:i+3,[15,30,200]],0))
