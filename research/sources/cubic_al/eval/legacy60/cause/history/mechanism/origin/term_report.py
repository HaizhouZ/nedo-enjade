import numpy as np,torch,csv
from pathlib import Path
d=Path(__file__).resolve().parent
norm=lambda a: a[:,2]/np.maximum(np.linalg.norm(a,axis=1),1e-30)
with open(d/'terms.csv','w') as f:
 w=csv.writer(f);w.writerow('arm source count avgZ signflip shrink relative_error'.split())
 for label in ['FFF','CCC']:
  def load(k):
   v=torch.load(d/f'terms_{label}_{k}.pt',map_location='cpu',weights_only=True).numpy()
   return v.reshape(-1,3,3).transpose(1,0,2)
  nF,tF,gF=load('F')
  nC,tC,gC=load('C')
  deltaN=nC-nF;deltaT=tC-tF
  err=(gC-gF)-deltaN-deltaT
  rel=np.linalg.norm(err)/np.linalg.norm(gC-gF)
  print(label,'relative check',rel,'med err',np.median(np.abs(err)))
  for k,v in [('F',gF),('N',gF+deltaN),('T',gF+deltaT),('NT',gF+deltaN+deltaT),('C',gC)]:
   h=norm(v)
   row=[label,k,len(h),h.mean(),(v[:,2]*gF[:,2]<0).mean(),(h>0).mean(),rel]
   w.writerow(row); print(k,np.round(row[3:6],4))
  print('raw total shift abs median',np.median(np.abs((gC-gF)[:,2])))
