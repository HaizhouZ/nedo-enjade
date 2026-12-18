import numpy as np,json,csv
from pathlib import Path
root=Path("rollout")
rows=[]
for name in ['PCG5x8_settled','PCG5x100_settled','minmap_native_settled','minmap_5x100_settled','minmap_15x20_settled','minmap_embedded_settled']:
 if not (root/(name+'.npz')).exists():continue
 f=np.load(root/(name+'.npz'))
 err=json.loads(str(f['error']))
 if err:print(name,'failed',err);continue
 assert len(f['stats'])==1800
 q=f['trial'][599:].reshape(-1,5,2601,3)
 q[0]=f['q'][599].reshape(5,2601,3)
 xy=q[...,0].astype(float)+1j*q[...,1]
 phi=np.rad2deg(np.unwrap(np.angle((xy*xy[:1].conj()).sum(-1)),axis=0))
 assert np.isfinite(q).all()
 data=f['metrics'][600:1200,-1,0].astype(float).sum(0)
 r=dict(method=name,deg1200=phi[600].mean(),deg1800=phi[-1].mean(),slip=data[5]/data[1],maxspeed=f['stats'][600:,1].max(),max_target_error=f['stats'][600:,2].max())
 print(r,'angles',phi[600]);rows.append(r)
 np.savetxt(root/(name+'_layers.csv'),phi,delimiter=',')
with open(root/'pcg_compare.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
