import numpy as np,csv
from pathlib import Path
root=Path(__file__).parent
s=np.load(root/'contact.npz')
rows=[]
for j in range(16):
 a=[]
 for k in range(605,1201,10):
  L,ft,R,g,phi,v,tphi,P,gap,c,ct=s[f'{k}_FB500_{j}'].T
  rhs=s[f'rhs_{k}_FB500_{j}'].item()
  den=R@v
  a.append([rhs,1e6*np.mean(phi**2)**.5,1e6*np.mean(tphi**2)**.5,gap.sum()/den*100 if den else np.nan])
  rows.append([k,j,*a[-1]])
 a=np.array(a)
 if j in [0,1,5,10,15]:print(j,np.nanmedian(a,0),np.percentile(a[:,0],[0,25,75,100]))
 if j==15:
  z=a[a[:,0]<=np.percentile(a[:,0],25)]
  print(len(z),np.median(z,0),sum(a[:,0]<.01),sum(a[:,0]<.001))
with open(root/'rhs.csv','w') as f:
 w=csv.writer(f);w.writerow('frame iteration rhs_rms normal_um tangent_um deficit_pct'.split());w.writerows(rows)
