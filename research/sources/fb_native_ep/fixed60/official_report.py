from pathlib import Path
import numpy as np,csv
p=Path(__file__).parent
fb=np.load(p/'ratio.npy')
o=[]
for date in ['05','08']:
 a=np.genfromtxt(p/f'official{date}.csv',delimiter=',',names=True).reshape(60,15)
 assert np.all(a['frame']==np.arange(605,1201,10)[:,None]) and np.all(a['iteration']==np.arange(1,16))
 o.append(a['fraction'].T)
 print(date,'15th all median mean p90 max pct, raw W median, applied count',np.percentile(a['fraction'][:,-1]*100,[50,90,100]),np.mean(a['fraction'][:,-1])*100,np.median(a['deficit_W'][:,-1]),np.sum(a['smoothed_count'][:,-1]),np.sum(a['loaded_count'][:,-1]))
z=np.concatenate([fb,np.array(o)],0)*100
with open(p/'all_models.csv','w') as f:
 w=csv.writer(f);w.writerow(['iteration','valid_frames']+[m+'_'+s+'_pct' for s in ['median','mean'] for m in ['FB500','PCG','official05','official08']])
 for j in range(15):
  x=z[:,j];x=x[:,np.isfinite(x).all(0)]
  r=[j+1,x.shape[1],*np.median(x,1),*np.mean(x,1)]
  print(*[round(float(v),6) for v in r]);w.writerow(r)
