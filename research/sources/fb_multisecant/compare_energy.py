from pathlib import Path
import numpy as np,csv
train={605,755,905,1055}
held={675,825,975,1125}
out=[]
for name,fn,method in [('PCG','210k','PCG'),('sec210','210k','multisecant'),('fit','pcg_fit','multisecant'),('scale','pcg_scale','multisecant')]:
 p=Path('eval')/fn/'frames.csv'
 if not p.exists():continue
 rows=list(csv.DictReader(open(p)))
 for group,sel in [('train',train),('held',held),('unseen',set(range(605,1201,10))-train),('all',set(range(605,1201,10)))]:
  for j in (1,5,15):
   data=[r for r in rows if r['method']==method and int(r['frame']) in sel and int(r['round'])==j]
   cols=['load_N','weighted_slip_mps','pct','gap_W','normal_um','tangent_um','rhs_rms']
   vals=[np.median([float(r[k]) for r in data]) for k in cols]
   out.append([name,group,j,len(data),*vals])
   if j==15 and group!='held':print(name,group,len(data),np.round(vals,5))
with open('eval/pcg_fit/compare.csv','w') as f:
 w=csv.writer(f);w.writerow(['method','group','round','frames']+cols);w.writerows(out)
