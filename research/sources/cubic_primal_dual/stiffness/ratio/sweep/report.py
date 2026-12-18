import numpy as np,pandas as pd
from pathlib import Path
D=Path(__file__).resolve().parent
S={};metrics=[];traces=[];pairs=[]
for f in sorted(D.glob('*_*_0.csv')):
 model,mult,_=f.stem.split('_'); m=float(mult)
 a=pd.read_csv(f)
 assert len(a)==480 and np.array_equal(a.frame.values.reshape(30,16)[:,0],np.arange(615,1201,20))
 assert np.array_equal(a.j,np.tile(np.arange(16),30))
 b=a.groupby('j').median(numeric_only=True)
 R=a.res.to_numpy().reshape(30,16)
 assert np.isfinite(R).all()
 S[model,m]=R
 d=dict(model=model,mult=m,R15p90=np.quantile(R[:,-1],.9),peak3=np.median(R[:,1:4].max(1)),R15_over_0=np.median(R[:,15]/R[:,0]),R3_over_0=np.median(R[:,3]/R[:,0]),n_rebound=(np.diff(R[:,5:],axis=1)>0).sum(),n15gt0=(R[:,15]>R[:,0]).sum())
 for j in [0,1,2,3,5,10,15]:
  for name,l in [('res','R'),('rhs','rhs'),('K_rms','K'),('chiZ','Z'),('chiL','L'),('chiT','T')]:d[l+str(j)]=b[name].iloc[j]
 for lo,hi in [(0,3),(3,5),(5,10),(10,15),(5,15),(0,15)]:
  ratios=(R[:,hi]/R[:,lo])**(1/(hi-lo))
  d[f'q{lo}_{hi}']=np.median(ratios)
  d[f'up{lo}_{hi}']=int((ratios>1).sum())
 metrics.append(d)
 for j in range(16):traces.append([model,m,j,*np.quantile(R[:,j],[.1,.5,.9])])
df=pd.DataFrame(metrics).sort_values(['model','mult'])
df.to_csv(D/'summary.csv',index=False)
pd.DataFrame(traces,columns=['model','mult','j','p10','median','p90']).to_csv(D/'traces.csv',index=False)
for model in sorted(set(df.model)):
 for lo,hi in [(.25,4.),(.0625,16.)]:
  if (model,hi) not in S:continue
  A=S[model,lo];B=S[model,hi]
  for label,x,y in [('R3',A[:,3],B[:,3]),('R15',A[:,15],B[:,15]),('R15/R0',A[:,15]/A[:,0],B[:,15]/B[:,0]),('R15/R5',A[:,15]/A[:,5],B[:,15]/B[:,5])]:
   pairs.append([model,lo,hi,label,int((y>x).sum()),*np.quantile(y/x,[.1,.5,.9])])
p=pd.DataFrame(pairs,columns=['model','lo','hi','metric','n_up','ratio10','ratio50','ratio90'])
p.to_csv(D/'pairs.csv',index=False)
print(df[df.mult.isin([.25,1,4,16])][['model','mult','R0','R3','R15','R15p90','R15_over_0','q5_10','q10_15','K3','K15']].round(3).to_string(index=False))
print(p[(p.lo==.25)&p.metric.isin(['R3','R15','R15/R0'])].round(2).to_string(index=False))
