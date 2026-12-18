import numpy as np,csv
from pathlib import Path
p=Path(__file__).parent
old=np.load(p/'contact.npz');new=np.load(p/'hybrid.npz')
summary=[];records=[];err=[]
for j in range(1,16):
 data=[]
 for k in range(605,1201,10):
  row=[]
  for m,s in [('FB500',old),('hybrid',new),(0,old)]:
   key=f'{k}_{m}_{j}'
   L,ft,R,g,phi,v,tphi,P,gap,c,ct=s[key].T
   cap=R@v
   exact=R*v*np.maximum(1-v/.01,0)**2
   ratio=gap.sum()/cap if cap else np.nan
   if m=='hybrid' and cap:err.append(abs(ratio-exact.sum()/cap))
   stats=[ratio*100,1e6*np.sqrt(np.mean(phi**2)),1e6*np.sqrt(np.mean(tphi**2)),float(s['rhs_'+key]) if m else np.nan,L.sum(),cap,gap.sum(),1e6*np.sqrt(np.mean(np.minimum(g,0)**2)),exact.sum()/cap*100 if cap else np.nan]
   records.append([k,j,m or 'PCG',*stats]);row.append(stats)
  data.append(row)
 z=np.array(data);mask=np.isfinite(z[:,:,0]).all(1)
 med=np.median(z,0);med[:,0]=np.median(z[mask,:,0],0)
 print(j,mask.sum(),'pct',med[:,0].round(6),'nFB',med[:,1].round(2),'tFB',med[:,2].round(2),'RHS',med[:2,3].round(5),'load',med[:,4].round(2),'ideal at old',np.nanmedian(z[:,0,8]).round(6))
 for idx,m in enumerate(['FB500','hybrid','PCG']):summary.append([j,m,mask.sum(),*med[idx]])
 if j==15:
  print('hybrid lower counts',np.sum(z[:,1,:]<z[:,0,:],0),'hybrid mean pct p90 max',np.nanmean(z[:,1,0]),np.nanpercentile(z[:,1,0],[90,100]),'negative gap rms',med[:,7],'capacity',med[:,5])
print('max law error',max(err))
keys='pct normal_um tangent_um rhs_rms load_N max_power_W gap_W negative_gap_um smooth_reference_pct'.split()
for name,header,a in [('hybrid_frames',['frame','round','method'],records),('hybrid_rounds',['round','method','valid_ratio_pairs'],summary)]:
 with open(p/(name+'.csv'),'w') as f:
  w=csv.writer(f);w.writerow(header+keys);w.writerows(a)
