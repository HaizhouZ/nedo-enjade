import numpy as np, csv
from pathlib import Path
rows=[]
def report(src,m,j,a):
 print(src,m,j,'D mean median',np.round([a[:,0].mean(),np.median(a[:,0])],6),'n,t med',np.round(np.median(a[:,1:3],0),3),'load vs slip vs normD',np.round([a[:,3].mean(),a[:,4].sum()/a[:,3].sum(),a[:,0].sum()/a[:,5].sum()],5))
 for k,row in enumerate(a):rows.append([src,m,j,(601+k if len(a)==600 else 605+10*k),*row])
for name in ['common','warm','../fb_endpoint/complement/common','../fb_endpoint/complement/warm']:
 s=np.load(('complement/' if '/' not in name else '')+name+'.npz')
 for m in ['native',0]:
  if f'605_{m}_15' not in s:continue
  for j in [5,15]:
   a=[]
   for k in range(605,1201,10):
    if m==0 and j==5:
     x,y=[s[f'{k}_{t}_0'] for t in [0,'native']]
     assert x.shape==y.shape and np.allclose(x,y,atol=1.e-6,rtol=1e-4),(name,k)
    L,ft,R,g,phi,v,tphi,P,gap,c,ct=s[f'{k}_{m}_{j}'].T
    np.testing.assert_allclose(gap,R*v+P,atol=1e-12)
    a.append([gap.sum(),1e6*np.sqrt(np.mean(phi**2)),1e6*np.sqrt(np.mean(tphi**2)),L.sum(),L@v,R@v])
   report(name,m,j,np.array(a))
for name in ('../contact3/rollout/fb15_settled','rollout/PCG5x8_settled','rollout/fbnative_settled'):
 d=np.load(name+'.npz');a=d['metrics'][600:1200,-1,0].astype(float)
 print(name,'mu',np.nanmin(a[:,14]/a[:,1]),np.nanmax(a[:,14]/a[:,1]))
 report('rollout',Path(name).stem,int(d['outer']),np.c_[.6*a[:,5]+a[:,9],np.full((600,2),np.nan),a[:,1],a[:,5],.6*a[:,5]])
with open('reconciled.csv','w') as f:
 w=csv.writer(f);w.writerow('source model iteration frame gap_W nfb_um tfb_um load_N load_times_slip capacity_W'.split());w.writerows(rows)
