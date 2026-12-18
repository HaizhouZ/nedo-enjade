import csv,numpy as np
old={(int(r['frame']),int(r['outer'])):r for r in csv.DictReader(open('energy/paired.csv'))}
zero={int(r['frame']):r for i in range(4) for r in csv.DictReader(open(f'energy/zero{i}.csv'))}
assert sorted(zero)==list(range(605,1201,10))
a=[]
for k in sorted(zero):
 for j in [0,1,15]:
  z=zero[k];r=old[k,j] if j else z
  row={s:float(r[s]) for s in old[k,1]}
  row.update({s:float(z[s+str(j)]) for s in ['fixed_diag','fixed_full','rms','cond']})
  a.append(row)
with open('energy/baseline.csv','w') as out:
 w=csv.DictWriter(out,fieldnames=list(a[0]));w.writeheader();w.writerows(a)
for s in a[0]:
 x=np.array([r[s] for r in a]).reshape(60,3)
 if s.endswith('rel'):print(s,x.max());continue
 if s in ('frame','outer'):continue
 print(s,'medians',np.median(x,0),'1/0 %.6g 15/0 %.6g 1/15 %.6g better %d/60'% (np.median(x[:,1]/x[:,0]),np.median(x[:,2]/x[:,0]),np.median(x[:,1]/x[:,2]),sum(x[:,2]<x[:,0])))
