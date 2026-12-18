import numpy as np,pandas as pd
from scipy.fft import dctn
from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parent)
axis=np.arange(51)
radius=np.hypot(axis[:,None],axis[None,:])
zones=[0,2,8,16,32,48,72]
names=['fb','soft','matched']
parts=[];raw=[];flows=[]
for key in names:
 if not Path(key+'_response.csv').exists():continue
 df=pd.read_csv(key+'_response.csv')
 assert df.frame.nunique()==30 and len(df)==30*128
 assert (abs(df.dx/df.amp-1)<.03).all()
 np.testing.assert_allclose(df.retained**2+df.off_axis**2,df.total**2)
 assert np.isfinite(df.total).all()
 parts.append(df.assign(law=key))
 v=pd.read_csv(key+'_native.csv')
 assert len(v)==390
 flows.append(v.assign(law=key))
 a=np.load(key+'_raw.npy',mmap_mode='r')
 for ii in range(30):
  # [outer, rhs/applied, layer, x, y, coord]
  f=a[ii].reshape(16,2,5,51,51,3).astype(float)
  sp=dctn(f,axes=(3,4),norm='ortho')
  power=(sp**2).sum(axis=(2,5))
  norm2=power.sum(axis=(2,3))
  np.testing.assert_allclose(norm2,(f**2).sum(axis=(2,3,4,5)),rtol=1e-10)
  for lo,hi in zip(zones,zones[1:]):
   idx=(radius>=lo)&(radius<hi)
   amp=np.sqrt(power[:,:,idx].sum(-1)/13005)*1e3
   frac=power[:,:,idx].sum(-1)/norm2
   for i,lab in enumerate(['rhs','applied']):
    for j in range(16):
     raw.append((key,615+20*ii,j,lab,lo,hi,idx.sum(),amp[j,i],frac[j,i],amp[j,i]/np.sqrt(idx.sum()/2601),amp[j,i]/amp[5,i],amp[j,i]/amp[14,i],np.sqrt(norm2[j,i]/13005)*1e3))
r=pd.concat(parts)
s=pd.DataFrame(raw,columns='law frame j field lo hi modes rms_mN share per_mode remaining5 remaining14 total_mN'.split())
s.to_csv('bands.csv',index=False)
s1=s.groupby(['law','field','j','lo']).median(numeric_only=True)
s1.to_csv('band_summary.csv')
agg=r.groupby(['law','frame','j','kind','mode','amp']).mean(numeric_only=True).reset_index()
summary=agg.groupby(['law','j','kind','mode','amp']).median(numeric_only=True)
summary['p90']=agg.groupby(['law','j','kind','mode','amp']).total.quantile(.9)
summary['contracted']=agg.assign(ok=agg.total<1).groupby(['law','j','kind','mode','amp']).ok.sum()
summary.to_csv('response_summary.csv')
native=pd.concat(flows)
native.groupby(['law','kind','mode']).median(numeric_only=True).to_csv('native_summary.csv')
print('max discrepancy um',native.discrepancy.max())
for key in r.law.unique():
 print(key)
 print(summary.reset_index().query('law==@key and j==14 and amp==1 and mode in [-2,-1,0,4,16,32,50,51]')[['kind','mode','stiffness','retained','total','off_axis','p90','contracted']].round(3).to_string(index=False))
 print(s1.loc[key,'applied',15][['rms_mN','share','per_mode','remaining5','remaining14']].round(3).to_string())
