import csv,numpy as np
raw=[r for i in range(4) for r in csv.DictReader(open(f'energy/results{i}.csv'))]
raw.sort(key=lambda r:(int(r['frame']),int(r['outer'])))
assert [(int(r['frame']),int(r['outer'])) for r in raw]==[(k,j) for k in range(605,1201,10) for j in [1,15]]
with open('energy/paired.csv','w') as out:
 w=csv.DictWriter(out,fieldnames=list(raw[0]));w.writeheader();w.writerows(raw)
old={(r['frame'],r['round']):float(r['merit_J']) for r in csv.DictReader(open('fixed60/full.csv')) if r['model']=='soc'}
a={s:np.array([float(r[s]) for r in raw]).reshape(60,2) for s in raw[0]}
o=np.array([old[r['frame'],r['outer']] for r in raw]).reshape(60,2)
print('original merit medians',np.median(o,0),'replay/original p10,50,90',np.percentile(a['train_J']/o,[10,50,90],axis=0))
for k in ['bulk_rel','schur_rel','action_rel','diag_rel']:print(k,'max',a[k].max())
a['full_vs_diag']=a['bulk_gap_J']/a['diag_J']
a['rot_share_pct']=100*a['rotation_lower_bound_J']/a['bulk_gap_J']
for k,v in a.items():
 if k in ['frame','outer'] or k.endswith('rel'):continue
 print(k,'medians',np.median(v,0),'p90',np.percentile(v,90,axis=0),'median 15/1',np.median(v[:,1]/v[:,0]),'improved',sum(v[:,1]<v[:,0]))
