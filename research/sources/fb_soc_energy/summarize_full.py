import numpy as np,csv
data=list(csv.DictReader(open('fixed60_full/full.csv')))
assert len(data)==60*16
for key in ('force_rms_N','cond_rms_N','soc_J','contact_work_J'):
 a=np.array([float(row[key]) for row in data]).reshape(60,16)
 print(key,'medians at 0,1,5,15',np.median(a[:,[0,1,5,15]],0),'better vs 0',sum(a[:,15]<a[:,0]))
d=np.load('fixed60_full/soc.npz')
a=[]
for k in range(605,1201,10):
 L,ft,R,g,phi,v,tphi,P,gap,c,ct=d[f'{k}_multisecant_15'].T
 a.append([L.sum(),R@v/R.sum() if R.sum()>0 else np.nan,100*np.abs(gap).sum()/(R@v) if R@v>0 else np.nan])
print('load slip abs_gap% medians',np.nanmedian(a,0),'valid',np.isfinite(a).all(axis=1).sum())
