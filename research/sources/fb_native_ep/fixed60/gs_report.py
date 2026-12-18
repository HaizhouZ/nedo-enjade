import csv
from pathlib import Path
import numpy as np
p=Path(__file__).parent
old=np.load(p/'contact.npz')
new=np.load(p/'gs1.npz')
methods=[('FB500',old),('gs1',new),('PCG',old)]
records=[];summary=[];audit=[]
for j in range(1,16):
    data=[]
    for k in range(605,1201,10):
        audit.append(float(new[f'normal_change_{k}_{j}']))
        row=[]
        for m,s in methods:
            key=f"{k}_{0 if m=='PCG' else m}_{j}"
            L,ft,R,g,phi,v,tphi,P,gap,c,ct=s[key].T
            cap=R@v
            rms=lambda x:1e6*np.sqrt(np.mean(x*x))
            stats=[100*gap.sum()/cap if cap else np.nan,rms(phi),rms(tphi),
                   float(s['rhs_'+key]) if m!='PCG' else np.nan,L.sum(),cap,
                   gap.sum(),rms(np.minimum(g,0)),max(0,np.max(ft-R,initial=0)),cap/R.sum() if R.sum() else np.nan]
            records.append([k,j,m,*stats])
            row.append(stats)
        data.append(row)
    z=np.array(data)
    mask=np.isfinite(z[:,:,0]).all(1)
    pct=z[mask,:,0]
    med=np.median(z,0)
    med[:,0]=np.median(pct,0)
    print(j,mask.sum(),'pct',med[:,0].round(5),'nFB',med[:,1].round(2),'tFB',med[:,2].round(2),'RHS',med[:2,3].round(6),'load',med[:,4].round(2))
    for idx,(m,_) in enumerate(methods):
        summary.append([j,m,mask.sum(),*med[idx],pct[:,idx].mean(),np.percentile(pct[:,idx],90),pct[:,idx].max()])
    if j==15:
        print('gs lower counts',np.sum(z[:,1,:]<z[:,0,:],0),'mean',pct.mean(0),'p90 max',np.percentile(pct,[90,100],axis=0),'power and gap',med[:,5:7])
print('max normal change',max(audit),'max cone excess',max(r[-2] for r in records if r[2]=='gs1'))
keys='pct normal_um tangent_um rhs_rms load_N max_power_W gap_W negative_gap_um cone_excess_N weighted_slip_mps'.split()
for name,header,a in [('gs_frames',['frame','round','method']+keys,records),('gs_rounds',['round','method','valid_ratio_pairs']+keys+['mean_pct','p90_pct','max_pct'],summary)]:
    with open(p/(name+'.csv'),'w') as f:
        w=csv.writer(f);w.writerow(header);w.writerows(a)
