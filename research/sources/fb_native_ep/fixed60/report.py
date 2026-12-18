from pathlib import Path
import csv,numpy as np
root=Path(__file__).resolve().parent
s=np.load(root/'contact.npz');old=np.load(root.parent/'complement/common.npz')
frames=range(605,1201,10)
a=np.full((2,15,60),np.nan);rows=[];same=0;errs=[]
for i,k in enumerate(frames):
 x=s[f'{k}_0_0'];y=old[f'{k}_0_0']
 np.testing.assert_array_equal(x,s[f'{k}_FB500_0'])
 assert x.shape==y.shape
 def sort(x):return x[np.lexsort(x.T)]
 same+=int(np.array_equal(sort(x),sort(y)))
 errs.append(abs(sort(x)-sort(y)).max())
 for m,name in enumerate(['FB500',0]):
  for j in range(1,16):
   L,ft,R,g,phi,v,tphi,P,gap,c,ct=s[f'{k}_{name}_{j}'].T
   np.testing.assert_allclose(R,.6*L,rtol=1e-6)
   np.testing.assert_allclose(gap,R*v+P,atol=1e-12)
   den=R@v;num=gap.sum()
   if den>0:a[m,j-1,i]=num/den
   rows.append([k,j,'PCG' if m else 'FB500',num,den,a[m,j-1,i],len(L)])
print('same old',same,'max diff',max(errs),'min denominator',min(r[4] for r in rows),'nonfinite',np.sum(~np.isfinite(a)))
with open(root/'frames.csv','w') as f:
 w=csv.writer(f);w.writerow('frame iteration solver deficit_W max_power_W fraction sphere_contacts'.split());w.writerows(rows)
with open(root/'rounds.csv','w') as f:
 w=csv.writer(f);w.writerow(['iteration','pairs','FB500_median_pct','PCG_median_pct','FB500_mean_pct','PCG_mean_pct','PCG_lower_frames'])
 for j in range(15):
  b=a[:,j,:];b=b[:,np.isfinite(b).all(0)]
  row=[j+1,b.shape[1],*np.median(b*100,1),*b.mean(1)*100,int(sum(b[0]>b[1]))]
  print(*[round(float(v),3) for v in row]);w.writerow(row)
np.save(root/'ratio.npy',a)
