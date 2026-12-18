from pathlib import Path
import torch,numpy as np,csv
d=Path(__file__).resolve().parent
def norm(y):return y[:,2]/np.linalg.norm(y,axis=1).clip(min=1e-25)
with open(d/'physical.csv','w') as f:
 w=csv.writer(f);w.writerow('trajectory term mean shrink flip deltaG'.split())
 for arm in ['FFF','CCC']:
  a,b=[torch.load(d/f'fullterms_{arm}_{k}.pt',map_location='cpu',weights_only=True).numpy().reshape(-1,4,3).transpose(1,0,2) for k in 'FC']
  (n,t,u,g),(N,T,U,G)=a,b
  print(arm,'bulk',np.linalg.norm(U-u)/np.linalg.norm(G-g),'max',abs(u-U).max())
  plane=(G-g)-(N-n)-(T-t)-(U-u)
  pn=plane*np.array([0,0,1]);pt=plane-pn
  dn=N-n+pn;dt=T-t+pt
  for k,v in [('FB',g),('mesh_normal',g+N-n),('floor_normal',g+pn),('normal',g+dn),('tangential',g+dt),('C',G)]:
   row=[arm,k,norm(v).mean(),(v[:,2]>0).mean(),(v[:,2]*g[:,2]<0).mean(),(norm(v)-norm(g)).mean()]
   w.writerow(row)
   print(k,np.round(row[2:],4))
  print('disagreement', ((g+dn)[:,2]*G[:,2]<0).sum())
