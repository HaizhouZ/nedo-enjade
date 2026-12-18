import csv,json,numpy as np
from pathlib import Path
out=Path('linear500k')
for folder in [Path('train'),out]:
 rows=[json.loads(l) for l in open(folder/'train.jsonl') if json.loads(l)['step']<=500000]
 print(folder,len(rows),rows[-1]['step'],rows[-1]['seconds'],'updates/s',(rows[-1]['step']-6000)/rows[-1]['seconds'],'peak observed',max(r['memory_gib'] for r in rows))
 print('sources',[(r['step'],r['source']) for i,r in enumerate(rows) if not i or r['source']!=rows[i-1]['source']])
 for k in ['accepted_fraction','backprop_fraction','descent_fraction','balance_rms','raw_sample_grad_max']:
  a=np.array([r[k] for r in rows[1:]])
  print(k,np.round([np.mean(a),np.median(a),np.max(a)],5))
 print('nonfinite',sum(any(isinstance(v,float) and not np.isfinite(v) for v in r.values()) for r in rows))
if not (out/'ablation.csv').exists():quit()
d=list(csv.DictReader(open(out/'ablation.csv')))
assert len(d)==1920,len(d)
for key in ['force_rms_N','cond_rms_N','hard_sq','hard_max','soc_J']:
 a=np.array([float(row[key]) for row in d]).reshape(2,60,16)
 assert np.isfinite(a).all()
 np.testing.assert_allclose(a[0,:,0],a[1,:,0],rtol=1e-4,atol=1e-7)
 if key=='hard_sq':print('aggregate gap L2 mm',np.sqrt(np.sum(a*a**0,axis=1))[:,[1,5,10,15]]*1e3)
 print(key,'wins',np.sum(a[1]<a[0],axis=0)[[1,5,10,15]],'median',np.median(a,axis=1)[:,[1,5,10,15]],'p90',np.quantile(a[:,:,15],.9,axis=1),'805',a[:,20,15])
for tag in ['clip','linear']:
 z=np.load(out/(tag+'_contacts.npz'))
 a=[]
 for k in range(605,1201,10):
  L,ft,R,g,phi,v,tphi,P,gap,c,ct=z[f'{k}_multisecant_15'].T
  a.append([L.sum(),R@v/R.sum() if R.sum()>0 else np.nan,100*np.abs(gap).sum()/(R@v) if R@v>0 else np.nan])
 print(tag,'load slip abs_gap% medians',np.nanmedian(a,0),'valid',np.isfinite(a).all(axis=1).sum())
